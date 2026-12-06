"""Retrospective linear MIC benchmarks for the archived E. coli ATCC 25922 data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AA = "ACDEFGHIKLMNPQRSTVWY"
HYDROPATHY = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                          1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
ROOT = Path(__file__).resolve().parent


def read_sequences(path):
    frame = pd.read_csv(path, keep_default_na=False)
    if frame.empty or not frame.sequence.str.fullmatch(f"[{AA}]+").all():
        raise ValueError(f"Expected nonempty canonical peptide sequences in {path}")
    return frame


def read_legacy():
    data = read_sequences(ROOT / "data/legacy_mic.csv")
    if not data.sequence.is_unique or not np.isfinite(data.mic_um).all() or (data.mic_um <= 0).any():
        raise ValueError("Expected unique sequences and positive finite MIC labels")
    return data


def read_curated_mic(path, medium, terminus):
    data = pd.read_csv(path, keep_default_na=False)
    needed = {"sequence", "mic_um", "operator", "label_role", "medium", "n_terminus", "c_terminus", "strain"}
    if missing := needed - set(data.columns):
        raise ValueError(f"Missing curated MIC columns: {sorted(missing)}")
    data = data[(data.label_role == "train_exact") & (data.operator == "=") &
                (data.medium == medium) & (data.c_terminus == terminus) &
                (data.n_terminus == "free") & (data.strain == "Escherichia coli ATCC 25922")].copy()
    data["mic_um"] = pd.to_numeric(data.mic_um, errors="coerce")
    if (data.empty or not data.sequence.str.fullmatch(f"[{AA}]+").all() or not data.sequence.is_unique
            or not np.isfinite(data.mic_um).all() or (data.mic_um <= 0).any()):
        raise ValueError("Selected curated cohort needs unique canonical sequences and positive exact MIC labels")
    return data.reset_index(drop=True)


def add_curated_options(parser):
    parser.add_argument("--mic-data", type=Path, help="Curated ATCC 25922 MIC CSV")
    parser.add_argument("--medium", default="MHB", help="Single medium for the curated cohort")
    parser.add_argument("--c-terminus", choices=["amide", "free_acid"], default="amide")


def descriptors(sequences):
    rows = []
    for seq in sequences:
        n = len(seq)
        hydro = np.array([HYDROPATHY[a] for a in seq])
        theta = np.arange(n) * np.deg2rad(100)
        sites = [i for i, a in enumerate(seq) if a == "C"]
        gaps = np.diff(sites) - 1
        rows.append([n, *[seq.count(a) / n for a in AA],
                     sum(seq.count(a) for a in "KR") - sum(seq.count(a) for a in "DE"),
                     hydro.mean(), abs(np.mean(hydro * np.exp(1j * theta))),
                     len(sites), sites[0] / n if sites else -1, sites[-1] / n if sites else -1,
                     gaps.min() if len(gaps) else -1, gaps.max() if len(gaps) else -1])
    return np.asarray(rows)


def bit_masks(sequence):
    masks = {}
    for i, residue in enumerate(sequence):
        masks[residue] = masks.get(residue, 0) | (1 << i)
    return masks


def edit_distance(pattern, masks, query):
    """Myers bit-vector Levenshtein distance for short amino-acid sequences."""
    n = len(pattern)
    high_bit = 1 << (n - 1)
    positive = (1 << n) - 1
    negative = 0
    distance = n
    for residue in query:
        equal = masks.get(residue, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        distance += bool(plus & high_bit) - bool(minus & high_bit)
        plus = (plus << 1) | 1
        minus <<= 1
        positive = minus | ~(vertical | plus)
        negative = plus & vertical
    return distance


def pair_distances(sequences):
    distances = np.zeros((len(sequences), len(sequences)), dtype=np.uint16)
    masks = [bit_masks(seq) for seq in sequences]
    for i, seq in enumerate(sequences):
        for j in range(i):
            distances[i, j] = distances[j, i] = edit_distance(seq, masks[i], sequences[j])
    return distances


def group_sequences(distances, lengths, threshold):
    parent = list(range(len(lengths)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(lengths)):
        max_length = np.maximum(lengths[i], lengths[:i])
        close = distances[i, :i] <= (1 - threshold + 1e-12) * max_length
        for j in np.flatnonzero(close):
            parent[root(int(j))] = root(i)
    return np.array([root(i) for i in range(len(lengths))])


def relative_similarity(distance, lengths_a, lengths_b):
    return 1 - distance / np.maximum(lengths_a[:, None], lengths_b)


def load_esm(model_name, device):
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = "cuda" if device == "auto" and torch.cuda.is_available() else device
    device = "cpu" if device == "auto" else device
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device).eval()
    ids = tokenizer.convert_tokens_to_ids(list(AA))
    if len(set(ids)) != len(AA) or tokenizer.unk_token_id in ids:
        raise ValueError("Model must have individual tokens for all 20 canonical amino acids")
    return torch, tokenizer, model, device


def embeddings(sequences, esm, batch_size):
    torch, tokenizer, model, device = esm
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(sequences), batch_size):
            tokens = tokenizer(sequences[i:i + batch_size], padding=True, return_tensors="pt",
                               return_special_tokens_mask=True).to(device)
            mask = tokens.attention_mask.bool() & ~tokens.pop("special_tokens_mask").bool()
            states = model.base_model(**tokens).last_hidden_state
            vectors.append(((states * mask.unsqueeze(-1)).sum(1) /
                            mask.sum(1, keepdim=True)).cpu().numpy())
    return np.vstack(vectors)


def models(x, embed=None):
    yield "descriptor_ridge", make_pipeline(StandardScaler(), Ridge(alpha=10)), x
    yield "descriptor_hgb", HistGradientBoostingRegressor(
        max_iter=150, max_leaf_nodes=15, l2_regularization=1, random_state=42), x
    if embed is not None:
        yield "esm_ridge", make_pipeline(StandardScaler(), Ridge(alpha=100)), embed
        yield "descriptor_esm_ridge", make_pipeline(StandardScaler(), Ridge(alpha=100)), np.hstack((x, embed))


def metrics(y, pred):
    residual = pred - y
    rho = spearmanr(y, pred).statistic if len(np.unique(pred)) > 1 and len(np.unique(y)) > 1 else np.nan
    return {"mae_log2": np.abs(residual).mean(), "rmse_log2": np.sqrt(np.mean(residual**2)),
            "spearman": rho, "within_1_dilution": np.mean(np.abs(residual) <= 1),
            "signed_bias_log2": residual.mean(), "n": len(y)}


def benchmark(args):
    data = read_curated_mic(args.mic_data, args.medium, args.c_terminus) if args.mic_data else read_legacy()
    legacy_split = args.mic_data is None and args.domain == "legacy150"
    if legacy_split:
        data = data[data.legacy_split.isin(["train", "valid"])].reset_index(drop=True)
    sequences = data.sequence.tolist()
    lengths = data.sequence.str.len().to_numpy()
    y = np.log2(data.mic_um.to_numpy())
    x = descriptors(sequences)
    dist = pair_distances(sequences)
    similarity = relative_similarity(dist, lengths, lengths)
    groups = group_sequences(dist, lengths, args.similarity)
    embed = None
    if args.esm:
        embed = embeddings(sequences, load_esm(args.esm, args.device), args.batch_size)
    splits = {"random5": KFold(5, shuffle=True, random_state=42).split(x),
              "group5": GroupKFold(5).split(x, groups=groups)}
    if legacy_split:
        splits["legacy"] = [(np.flatnonzero(data.legacy_split == "train"),
                             np.flatnonzero(data.legacy_split == "valid"))]
    predictions = []
    for split, folds in splits.items():
        for fold, (train, test) in enumerate(folds, 1):
            sim = similarity[np.ix_(test, train)]
            # For exact nearest-neighbor ties, use the median of the tied training labels.
            best = sim.max(1)
            nearest = np.array([np.median(y[train][row == maximum]) for row, maximum in zip(sim, best)])
            predictors = {"training_median": np.full(len(test), np.median(y[train])),
                          "nearest_sequence": nearest}
            for name, estimator, features in models(x, embed):
                estimator.fit(features[train], y[train])
                predictors[name] = estimator.predict(features[test])
            for name, pred in predictors.items():
                predictions.append(pd.DataFrame({
                    "split": split, "fold": fold, "model": name,
                    "sequence": data.sequence.iloc[test].to_numpy(), "group": groups[test],
                    "length": lengths[test], "cys_count": [sequences[i].count("C") for i in test],
                    "observed_log2": y[test], "predicted_log2": pred, "nearest_train_similarity": best,
                }))
    all_predictions = pd.concat(predictions, ignore_index=True)
    summary = []
    for (split, name), frame in all_predictions.groupby(["split", "model"], sort=False):
        for subset, selection in [("all", np.ones(len(frame), dtype=bool)),
                                  ("11_12_aa", frame.length.isin([11, 12])),
                                  ("exactly_3_cys", frame.cys_count.eq(3)),
                                  ("11_12_aa_exactly_3_cys", frame.length.isin([11, 12]) & frame.cys_count.eq(3))]:
            part = frame[selection]
            if not part.empty:
                summary.append({"split": split, "model": name, "subset": subset,
                                **metrics(part.observed_log2.to_numpy(), part.predicted_log2.to_numpy()),
                                "median_nearest_train_similarity": part.nearest_train_similarity.median()})
    args.output.mkdir(parents=True, exist_ok=True)
    all_predictions.to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output / "metrics.csv", index=False)
    data.assign(group=groups).to_csv(args.output / "data_groups.csv", index=False)
    pd.Series({"domain": "curated_exact" if args.mic_data else args.domain,
               "mic_data": str(args.mic_data) if args.mic_data else None,
               "medium": args.medium if args.mic_data else None,
               "c_terminus": args.c_terminus if args.mic_data else None,
               "n": len(data), "similarity_threshold": args.similarity,
               "n_groups": len(set(groups)), "largest_group": int(pd.Series(groups).value_counts().max()),
               "esm": args.esm or "none"}).to_json(args.output / "run.json", indent=2)


def add_esm_options(parser):
    parser.add_argument("--esm", help="Hugging Face ESM-2 model ID or local model folder")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["all", "legacy150"], default="legacy150")
    parser.add_argument("--similarity", type=float, default=0.8)
    parser.add_argument("--output", type=Path, required=True)
    add_curated_options(parser)
    add_esm_options(parser)
    args = parser.parse_args()
    if not 0 < args.similarity <= 1 or args.batch_size < 1:
        parser.error("Require 0 < similarity <= 1 and positive batch size")
    benchmark(args)
