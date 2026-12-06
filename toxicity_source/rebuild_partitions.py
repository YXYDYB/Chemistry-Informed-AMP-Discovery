"""Reconstruct exact outer and inner memberships from the archived group assignments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from binary_toxicity import ENDPOINT_FILES, ROOT
from tune_families import endpoint_splits, group_table, write_csv
from tune_refined import load_datasets

SEEDS = {"hemolysis": 77, "general_toxicity": 42}
FOLDS = 5


def assignments(data, shared, endpoint):
    indexed = shared.set_index("sequence").loc[data.sequence].reset_index(drop=True)
    y = data.label.to_numpy(dtype=int)
    short = data.sequence.str.len().isin([11, 12]).to_numpy()
    groups = indexed.group.to_numpy()
    outer = indexed.outer_fold.to_numpy()
    base = pd.DataFrame({"sequence": data.sequence, "label": y, "group": groups,
                         "assigned_outer_fold": outer, "length": data.sequence.str.len(),
                         "cys_count": data.sequence.str.count("C")})
    memberships, counts = [], []
    splits = endpoint_splits(endpoint, data.sequence.tolist(), y, groups, outer, FOLDS)
    for stage, kept, test, inner in splits:
        frame = base.copy()
        frame.insert(0, "stage", stage)
        frame["outer_role"] = "train_removed_90pct"
        frame.loc[kept, "outer_role"] = "train_kept"
        if test is not None:
            frame.loc[test, "outer_role"] = "test"
            if set(groups[kept]) & set(groups[test]):
                raise ValueError("Outer train and test share a sequence group")
        frame["inner_validation_fold"] = 0
        for i, (train, validation) in enumerate(inner, 1):
            frame.loc[validation, "inner_validation_fold"] = i
            frame[f"inner_train_kept_fold_{i}"] = frame.index.isin(train).astype(int)
            if set(groups[train]) & set(groups[validation]):
                raise ValueError("Inner train and validation share a sequence group")
            counts.append(count_row(stage, i, train, validation, y, short))
        eval_ids = test if test is not None else np.array([], dtype=int)
        counts.append(count_row(stage, "outer_or_final", kept, eval_ids, y, short))
        memberships.append(frame)
    return pd.concat(memberships, ignore_index=True), pd.DataFrame(counts)


def count_row(stage, fold, train, heldout, y, short):
    return {"stage": stage, "inner_fold": fold, "train_after_90pct": len(train),
            "train_pos": int(y[train].sum()), "train_neg": int((y[train] == 0).sum()),
            "validation_or_test": len(heldout), "heldout_pos": int(y[heldout].sum()),
            "heldout_neg": int((y[heldout] == 0).sum()), "heldout_11_12aa": int(short[heldout].sum()),
            "heldout_11_12aa_pos": int(y[heldout[short[heldout]]].sum())}


def run(args):
    datasets = load_datasets(args)
    union = sorted(set().union(*(set(x.sequence) for x in datasets.values())))
    args.output.mkdir(parents=True, exist_ok=True)
    for endpoint, seed in SEEDS.items():
        saved = pd.read_csv(ROOT / "partitions" / f"shared_outer_seed{seed}.csv")
        if saved.sequence.tolist() != union or not saved.outer_fold.isin(range(1,FOLDS+1)).all():
            raise ValueError("Archived groups do not match the curated input sequences")
        if saved.groupby("group").outer_fold.nunique().max() != 1:
            raise ValueError("A group crosses outer folds")
        if args.check_outer:
            path = args.output / f"recompute_seed{seed}"
            path.mkdir(exist_ok=True)
            actual = group_table(datasets, FOLDS, path, seed=seed)
            pd.testing.assert_frame_equal(actual, saved)
        frame, counts = assignments(datasets[endpoint], saved, endpoint)
        write_csv(args.output / f"{endpoint}_memberships.csv", frame)
        write_csv(args.output / f"{endpoint}_fold_counts.csv", counts)
        keep = frame[frame.stage.eq("final_fit") & frame.outer_role.eq("train_kept")]
        write_csv(args.output / f"{endpoint}_final_train.csv", keep[["sequence","label","group"]])
        print(endpoint, "eligible", len(datasets[endpoint]), "final training", len(keep), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "partitions")
    parser.add_argument("--check-outer", action="store_true", help="Recompute and compare outer group maps")
    parser.set_defaults(smoke=False)
    run(parser.parse_args())
