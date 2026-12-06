"""Fit or score the two finalized sequence-based peptide risk models."""

import argparse
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from benchmark import AA
from binary_toxicity import ROOT
from peptide_families import SCHEMA, TABLE_DIR, TABLES
from tune_binary import estimator
from tune_families import feature_subsets, file_sha, write_atomic, write_csv
from tune_hemolysis_ap import descriptors
from tune_refined import make_features

SPECS = json.loads((ROOT / "model_specs.json").read_text(encoding="utf-8"))
ALL_FAMILIES = feature_subsets(False)
CANONICAL = re.compile(f"[{AA}]{{5,35}}")
DEFAULT_MODELS = ROOT / "models" / "peptide_toxicity_models.joblib"
SCORE_COLUMNS = tuple(f"{endpoint}_score" for endpoint in SPECS)


def feature_matrix(endpoint, sequences):
    if endpoint == "hemolysis":
        return descriptors(sequences, ["S085_plus_compact"])["S085_plus_compact"]
    if endpoint == "general_toxicity":
        return make_features(sequences, [("S018", "extra_trees")], {"S018": ALL_FAMILIES["S018"]})["S018"]
    raise ValueError(f"Unknown endpoint: {endpoint}")


def descriptor_identity():
    return {"schema": SCHEMA, "tables": {name: file_sha(TABLE_DIR / name) for name in TABLES},
            "extractor_sha256": {name: file_sha(ROOT / name) for name in
                                 ("benchmark.py", "peptide_families.py", "tune_refined.py",
                                  "tune_hemolysis_ap.py", "binary_toxicity.py")}}


def train(partitions=ROOT / "partitions", output=DEFAULT_MODELS, jobs=4):
    models, hashes = {}, {}
    excluded = set(pd.read_csv(ROOT / "data" / "historical_linear.csv").sequence)
    for endpoint, spec in SPECS.items():
        path = Path(partitions) / f"{endpoint}_final_train.csv"
        frame = pd.read_csv(path, dtype={"sequence": str})
        observed = frame.label.value_counts().to_dict()
        if (not frame.sequence.is_unique or not frame.sequence.str.fullmatch(CANONICAL).fillna(False).all()
                or observed != {0: spec["final_neg"], 1: spec["final_pos"]}
                or len(frame) != spec["final_n"] or set(frame.sequence) & excluded):
            raise ValueError(f"Unexpected fixed training data for {endpoint}: {path}")
        x = feature_matrix(endpoint, frame.sequence.tolist())
        if x.shape[1] != spec["feature_columns"]:
            raise ValueError(f"Descriptor dimensions differ from the finalized {endpoint} model")
        with threadpool_limits(limits=1, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
            models[endpoint] = estimator("extra_trees", spec["parameters"], jobs).fit(x, frame.label.to_numpy())
        hashes[endpoint] = file_sha(path)
        print(f"Fitted {endpoint}: {len(frame):,} sequences × {x.shape[1]:,} features", flush=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"models": models, "specs": SPECS, "sklearn_version": sklearn.__version__,
              "numpy_version": np.__version__, "descriptors": descriptor_identity(),
              "training_file_sha256": hashes}
    write_atomic(output, lambda path: joblib.dump(bundle, path, compress=3))
    print(f"Saved {output}", flush=True)


def load_models(path=DEFAULT_MODELS):
    bundle = joblib.load(path)
    if bundle.get("sklearn_version") != sklearn.__version__:
        raise ValueError(f"Model scikit-learn version: {bundle.get('sklearn_version')}. "
                         f"Current version: {sklearn.__version__}. Use the pinned environment or refit locally.")
    if bundle.get("descriptors") != descriptor_identity() or bundle.get("specs") != SPECS:
        raise ValueError("Feature definitions or model specifications differ from the trained bundle")
    return bundle


def predict_scores(sequences, bundle, batch_size=1024):
    """Return one row per input peptide, keeping its order and any repeated sequences."""
    sequences = [str(s).strip().upper() for s in sequences]
    for i, seq in enumerate(sequences, 1):
        if not CANONICAL.fullmatch(seq):
            raise ValueError(f"Input sequence {i}: expected 5–35 canonical amino acids")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    unique = list(dict.fromkeys(sequences))
    index = {s: i for i, s in enumerate(unique)}
    select = np.array([index[s] for s in sequences], dtype=int)
    result = {}
    for endpoint, model in bundle["models"].items():
        chunks = []
        for start in range(0, len(unique), batch_size):
            x = feature_matrix(endpoint, unique[start:start+batch_size])
            chunks.append(model.predict_proba(x)[:, 1])
        scores = np.concatenate(chunks) if chunks else np.array([], dtype=float)
        result[f"{endpoint}_score"] = scores[select]
    return pd.DataFrame(result, columns=SCORE_COLUMNS)


def score(args):
    frame = pd.read_csv(args.input, dtype={"sequence": str}, keep_default_na=False)
    if "sequence" not in frame:
        raise ValueError("Input CSV needs a sequence column")
    if set(SCORE_COLUMNS) & set(frame.columns):
        raise ValueError("Input already contains output score columns")
    outputs = predict_scores(frame.sequence, load_models(args.models), args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, pd.concat([frame, outputs], axis=1))
    print(f"Scored {len(frame):,} rows: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--partitions", type=Path, default=ROOT / "partitions")
    fit.add_argument("--output", type=Path, default=DEFAULT_MODELS)
    fit.add_argument("--jobs", type=int, default=4)
    predict = sub.add_parser("score")
    predict.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    try:
        if args.action == "train":
            if args.jobs < 1:
                raise ValueError("jobs must be positive")
            train(args.partitions, args.output, args.jobs)
        else:
            score(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
