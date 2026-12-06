"""Search a focused set of hemolysis models using grouped 11–12-aa AP."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from binary_toxicity import ENDPOINT_FILES, ROOT, sequence_table
from peptide_families import TABLE_DIR, TABLES
from tune_binary import estimator
from tune_families import (GROUP_SIMILARITY, REDUNDANCY, endpoint_splits, feature_subsets, file_sha,
                           group_table, run_lock, write_atomic, write_csv, write_json)
from tune_refined import (ET, HGB, compute_trial, csv_trial, grids, load_datasets, make_features,
                          metrics_rows, predictions, subset_masks)

FAMILIES = {view: feature_subsets(False)[view] for view in ("S055", "S085")}
BASES = {"S085": ET, "compact": ET, "S085_plus_compact": ET, "S055_reference": HGB}
CANDIDATES = {**{name: (name,) for name in BASES}, "S085_compact_mean": ("S085", "compact")}
REFERENCE = {"learning_rate": 0.08, "max_iter": 140, "max_leaf_nodes": 15, "min_samples_leaf": 10}
SEED = 77


def descriptors(sequences, bases):
    views = {"S085_plus_compact": ["S085", "compact"], "S055_reference": ["S055"]}
    requested = {view for base in bases for view in views.get(base, [base])}
    feature = make_features(sequences, [(view, ET) for view in requested], FAMILIES)
    return {base: (feature[base] if base in feature else
                   np.ascontiguousarray(np.column_stack([feature[view] for view in views[base]]),
                                        dtype=np.float32))
            for base in bases}


def table_hashes():
    return {name: file_sha(TABLE_DIR / name) for name in TABLES}


def configuration(args, folds, grid):
    return {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "smoke": args.smoke, "folds": folds, "outer_seed": args.seed, "inner_seed": 15,
            "group_similarity": GROUP_SIMILARITY, "training_redundancy": REDUNDANCY,
            "selection": "inner_pooled_11_12_aa_ap_then_mean_all_ap",
            "candidates": {name: list(bases) for name, bases in CANDIDATES.items()},
            "base_algorithms": BASES, "parameters": grid,
            "data_sha256": {key: file_sha(args.data / name) for key, name in ENDPOINT_FILES.items()},
            "historical_sha256": file_sha(ROOT / "data/historical_linear.csv"),
            "tables": table_hashes(),
            "code_sha256": {name: file_sha(ROOT / name) for name in
                            ("tune_hemolysis_ap.py", "tune_refined.py", "tune_families.py",
                             "tune_binary.py", "peptide_families.py", "binary_toxicity.py",
                             "benchmark.py", "screen_multiobjective.py")}}


def ap_key(short_ap, all_ap):
    return (-1.0 if short_ap is None else short_ap, all_ap)


def base_search(path, matrix, algorithm, params, y, short, kept, test, inner, validation, jobs):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows, best, best_scores = [], None, None
    for setting in params:
        row, scores = compute_trial(matrix, y, short, inner, algorithm, setting, jobs)
        rows.append(row)
        key = ap_key(row["inner_short_ap"], row["inner_mean_ap"])
        if best is None or key > ap_key(best["inner_short_ap"], best["inner_mean_ap"]):
            best, best_scores = row, scores[validation]
    result = {"trials": rows, "best": best, "validation_scores": best_scores.tolist()}
    if test is not None:
        fit = estimator(algorithm, best["parameters"], jobs).fit(matrix[kept], y[kept])
        result["test_scores"] = fit.predict_proba(matrix[test])[:, 1].tolist()
    write_json(path, result)
    return result


def blend(results, names, key):
    return np.mean([results[name][key] for name in names], axis=0)


def comparison_rows(results, y, short, inner, validation):
    labels = y[validation]
    short_mask = short[validation]
    short_labels = labels[short_mask]
    offsets = np.cumsum([0, *[len(v) for _, v in inner]])
    for name, components in CANDIDATES.items():
        score = blend(results, components, "validation_scores")
        ap_all = [average_precision_score(labels[a:b], score[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]
        ap_short = (float(average_precision_score(short_labels, score[short_mask]))
                    if np.unique(short_labels).size == 2 else None)
        yield {"candidate": name, "components": list(components),
               "component_parameters": {key: results[key]["best"]["parameters"] for key in components},
               "inner_short_n": len(short_labels), "inner_short_positives": int(short_labels.sum()),
               "inner_short_ap": ap_short, "inner_mean_ap": float(np.mean(ap_all))}


def train_stages(args, data, groups, folds, grid, metadata):
    sequences = data.sequence.tolist()
    y = data.label.to_numpy(dtype=int)
    short = subset_masks(data.sequence)["11_12_aa"]
    indexed = groups.set_index("sequence").loc[sequences]
    features = descriptors(sequences, BASES)
    stages = ["final_fit"] if args.action == "fit" else range(1, folds + 1)
    table, trials, predicted = [], [], []
    for fold, kept, test, inner in endpoint_splits("hemolysis", sequences, y, indexed.group.to_numpy(),
                                                   indexed.outer_fold.to_numpy(), folds, stages=stages):
        validation = np.concatenate([v for _, v in inner])
        directory = args.output / "checkpoints" / str(fold)
        directory.mkdir(parents=True, exist_ok=True)
        results = {}
        for name, algorithm in BASES.items():
            path = directory / f"{name}.json"
            status = "reused" if path.exists() else "done"
            result = base_search(path, features[name], algorithm, grid[name], y, short,
                                 kept, test, inner, validation, args.jobs)
            results[name] = result
            trials.extend({"outer_fold": fold, "base": name, "algorithm": algorithm, **csv_trial(row)}
                          for row in result["trials"])
            print(f"hemolysis fold {fold} | {name} {status} | "
                  f"inner short AP={result['best']['inner_short_ap']}", flush=True)
        rows = list(comparison_rows(results, y, short, inner, validation))
        selected = (next(row for row in rows if row["candidate"] == args.candidate) if args.candidate else
                    max(rows, key=lambda row: ap_key(row["inner_short_ap"], row["inner_mean_ap"])))
        table.extend({"outer_fold": fold, **csv_trial(row), "selected": row is selected} for row in rows)
        if test is None:
            components = {}
            for name in selected["components"]:
                params = selected["component_parameters"][name]
                components[name] = estimator(BASES[name], params, args.jobs).fit(features[name][kept], y[kept])
            bundle = {"metadata": metadata, "candidate": selected["candidate"], "models": components}
            write_csv(args.output / "final_candidates.csv", pd.DataFrame(table))
            write_csv(args.output / "final_inner_trials.csv", pd.DataFrame(trials))
            write_atomic(args.output / "hemolysis_ap_model.joblib", lambda path: joblib.dump(bundle, path, compress=3))
            print(f"fit complete | {selected['candidate']} | training n={len(kept)}", flush=True)
            return
        for name, components in {**CANDIDATES, "inner_selected": tuple(selected["components"])}.items():
            score = blend(results, components, "test_scores")
            actual = selected["candidate"] if name == "inner_selected" else name
            entry = {"feature_set": actual, "algorithm": "mean_score" if len(components) > 1 else BASES[components[0]]}
            predicted.append(predictions("hemolysis", fold, name, entry, data.iloc[test], indexed.iloc[test],
                                         score, 0.5))
    frame = pd.concat(predicted, ignore_index=True)
    if frame.duplicated(["comparison", "sequence"]).any() or not frame.groupby("comparison").size().eq(len(data)).all():
        raise RuntimeError("Each strategy must have exactly one prediction per sequence")
    fold_rows = pd.DataFrame(metrics_rows(frame, ["endpoint", "comparison", "outer_fold"]))
    pooled = pd.DataFrame(metrics_rows(frame, ["endpoint", "comparison"]))
    baseline = fold_rows.loc[fold_rows.comparison.eq("S085"), ["outer_fold", "subset", "average_precision"]]
    baseline = baseline.rename(columns={"average_precision": "S085_ap"})
    fold_rows = fold_rows.merge(baseline, on=["outer_fold", "subset"], validate="many_to_one")
    fold_rows["ap_delta_vs_S085"] = fold_rows.average_precision - fold_rows.S085_ap
    (args.output / "evaluation_complete.json").unlink(missing_ok=True)
    write_csv(args.output / "metrics.csv", pooled)
    write_csv(args.output / "outer_folds_metrics.csv", fold_rows)
    write_csv(args.output / "outer_predictions.csv", frame)
    write_csv(args.output / "inner_candidates.csv", pd.DataFrame(table))
    write_csv(args.output / "inner_trials.csv", pd.DataFrame(trials))
    write_json(args.output / "evaluation_complete.json", {"rows": len(frame)})
    print(f"evaluate complete | {args.output}", flush=True)


def run(args):
    if args.action == "score":
        bundle = joblib.load(args.models)
        if bundle["metadata"]["sklearn"] != sklearn.__version__ or bundle["metadata"]["tables"] != table_hashes():
            raise ValueError("Scoring requires the same scikit-learn version and descriptor tables")
        frame = sequence_table(args.candidates, {"sequence"})
        if not frame.sequence.str.len().between(5, 35).all():
            raise ValueError("Scoring expects peptide lengths of 5–35 aa")
        if "hemolysis_ap_score" in frame:
            raise ValueError("Input already contains hemolysis_ap_score. Start from the unscored input.")
        matrices = descriptors(frame.sequence.tolist(), bundle["models"])
        scores = [fit.predict_proba(matrices[name])[:, 1] for name, fit in bundle["models"].items()]
        frame["hemolysis_ap_score"] = np.mean(scores, axis=0)
        frame["hemolysis_ap_model"] = bundle["candidate"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, frame)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    folds = 2 if args.smoke else 5
    grid = {name: ([REFERENCE | ({"max_iter": 5} if args.smoke else {})]
                   if name == "S055_reference" else grids(args.smoke)[algorithm])
            for name, algorithm in BASES.items()}
    metadata = configuration(args, folds, grid)
    with run_lock(args.output):
        manifest = args.output / "run.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            digest = saved.pop("group_sha256")
            if saved != metadata or digest != file_sha(args.output / "outer_folds.csv"):
                raise ValueError("Settings or cached group table changed. Use a new --output directory.")
        elif (args.output / "checkpoints").exists():
            raise ValueError("Checkpoints without matching run.json. Use a new --output directory.")
        if args.action == "fit" and not (args.output / "evaluation_complete.json").exists():
            raise ValueError("Complete evaluate in this directory before fit.")
        datasets = load_datasets(args)
        groups = group_table(datasets, folds, args.output, seed=args.seed)
        if not manifest.exists():
            write_json(manifest, {**metadata, "group_sha256": file_sha(args.output / "outer_folds.csv")})
        if args.action == "evaluate":
            print(f"Planned fits: {folds * (folds * sum(map(len, grid.values())) + len(BASES))}.",
                  flush=True)
        with threadpool_limits(limits=args.jobs, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            train_stages(args, datasets["hemolysis"], groups, folds, grid, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("evaluate", "fit"):
        sub = subs.add_parser(action)
        sub.add_argument("--data", type=Path, default=ROOT / "data")
        sub.add_argument("--output", type=Path)
        sub.add_argument("--seed", type=int, default=SEED)
        sub.add_argument("--jobs", type=int, default=4)
        sub.add_argument("--smoke", action="store_true")
        if action == "fit":
            sub.add_argument("--candidate", choices=list(CANDIDATES))
        else:
            sub.set_defaults(candidate=None)
    score = subs.add_parser("score")
    score.add_argument("--models", type=Path, required=True)
    score.add_argument("--candidates", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action != "score":
        if args.jobs < 1 or not 0 <= args.seed < 2 ** 32:
            parser.error("Require --jobs >= 1 and --seed in [0, 2**32 - 1].")
        if args.output is None:
            folder = "hemolysis_ap_smoke" if args.smoke else f"hemolysis_ap_seed{args.seed}"
            args.output = ROOT / "results" / folder
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
