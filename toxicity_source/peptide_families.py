"""Sequence descriptors adapted from the original multiclass feature.py."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from benchmark import AA

FAMILIES = (
    "AAC", "DDE", "Z-scale", "Geary", "GAAC", "CTDD", "CKSAAGP", "GTPC",
    "PAAC", "CTriad", "AAindex", "GDPC", "CTDT", "DPC", "CKSAAP", "KSCtriad", "SR",
)
SCHEMA = "legacy-17-v1"
TABLE_DIR = Path(__file__).resolve().parent / "data" / "legacy_descriptor_tables"
TABLES = ("AAindex1.txt", "Geary_AAidx.txt", "PAAC.txt")
AA_CODES = {aa: i for i, aa in enumerate(AA)}
GROUPS_5 = ("GAVLMI", "FYW", "KRH", "DE", "STCPNQ")
GROUPS_7 = ("AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C")
CTD_GROUPS = (
    ('RKEDQN', 'GASTPHY', 'CLVIMFW'),  # hydrophobicity_PRAM900101
    ('QSTNGDE', 'RAHCKMV', 'LYPFIW'),  # hydrophobicity_ARGP820101
    ('QNGSWTDERA', 'HMCKV', 'LPFYI'),  # hydrophobicity_ZIMJ680101
    ('KPDESNQT', 'GRHA', 'YMFWLCVI'),  # hydrophobicity_PONP930101
    ('KDEQPSRNTG', 'AHYMLV', 'FIWC'),  # hydrophobicity_CASG920101
    ('RDKENQHYP', 'SGTAW', 'CVLIMF'),  # hydrophobicity_ENGD860101
    ('KERSQD', 'NTPG', 'AYHWVMFLIC'),  # hydrophobicity_FASG890101
    ('GASTPDC', 'NVEQIL', 'MHKFRYW'),  # normwaalsvolume
    ('LIFWCMVY', 'PATGS', 'HQRKNED'),  # polarity
    ('GASDT', 'CPNVEQIL', 'KMHFRYW'),  # polarizability
    ('KR', 'ANCQGHILMFPSTWYV', 'DE'),  # charge
    ('EALMQKRH', 'VIYCWFT', 'GNPSD'),  # secondarystruct
    ('ALFCGIVW', 'RKQEND', 'MSPTHY'),  # solventaccess
)
Z_SCALE = np.array([
    [0.24, -2.32, 0.6, -0.14, 1.3],  # A
    [0.84, -1.67, 3.71, 0.18, -2.65],  # C
    [3.98, 0.93, 1.93, -2.46, 0.75],  # D
    [3.11, 0.26, -0.11, -0.34, -0.25],  # E
    [-4.22, 1.94, 1.06, 0.54, -0.62],  # F
    [2.05, -4.06, 0.36, -0.82, -0.38],  # G
    [2.47, 1.95, 0.26, 3.9, 0.09],  # H
    [-3.89, -1.73, -1.71, -0.84, 0.26],  # I
    [2.29, 0.89, -2.49, 1.49, 0.31],  # K
    [-4.28, -1.3, -1.49, -0.72, 0.84],  # L
    [-2.85, -0.22, 0.47, 1.94, -0.98],  # M
    [3.05, 1.62, 1.04, -1.15, 1.61],  # N
    [-1.66, 0.27, 1.84, 0.7, 2.0],  # P
    [1.75, 0.5, -1.44, -1.34, 0.66],  # Q
    [3.52, 2.5, -3.5, 1.99, -0.17],  # R
    [2.39, -1.07, 1.15, -1.39, 0.67],  # S
    [0.75, -2.18, -1.12, -1.46, -0.4],  # T
    [-2.59, -2.64, -1.54, -0.85, -0.02],  # V
    [-4.36, 3.94, 0.59, 3.44, -1.59],  # W
    [-2.54, 2.44, 0.43, 0.04, -1.47],  # Y
])
CODONS = np.array([4, 2, 2, 2, 2, 4, 2, 3, 2, 6, 1, 2, 4, 2, 6, 6, 4, 4, 1, 2]) / 61
DDE_MEAN = np.outer(CODONS, CODONS).ravel()
DDE_STD = np.sqrt(DDE_MEAN * (1 - DDE_MEAN))


def group_codes(groups):
    labels = {aa: i for i, members in enumerate(groups) for aa in members}
    return np.array([labels[aa] for aa in AA])


GROUP_CODE_5 = group_codes(GROUPS_5)
GROUP_CODE_7 = group_codes(GROUPS_7)
CTD_CODES = np.array([group_codes(groups) for groups in CTD_GROUPS])
OVERLAPS = {
    "CKSAAGP": ("GDPC", 25),
    "CKSAAP": ("DPC", 400),
    "KSCtriad": ("CTriad", 343),
}


@lru_cache(maxsize=None)
def read_table(name):
    header, *lines = (TABLE_DIR / name).read_text(encoding="utf-8").splitlines()
    alphabet = "".join(header.split()[1:])
    values = np.array([[float(x) for x in row.split()[1:]] for row in lines if row.strip()])
    return alphabet, values[:, [alphabet.index(aa) for aa in AA]].T


def dimensions(width):
    return {
        "AAC": 20, "DDE": 400, "Z-scale": width * 5, "Geary": 16, "GAAC": 5, "CTDD": 195,
        "CKSAAGP": 75, "GTPC": 125, "PAAC": 23, "CTriad": 343,
        "AAindex": width * read_table("AAindex1.txt")[1].shape[1],
        "GDPC": 25, "CTDT": 39, "DPC": 400, "CKSAAP": 1200, "KSCtriad": 686, "SR": width * 20,
    }


def feature_slices(families):
    """Keep one copy of each gap-zero block, even when both families are selected."""
    for family in families:
        if family in OVERLAPS:
            equivalent, width = OVERLAPS[family]
            if equivalent in families:
                yield family, width
                continue
        yield family, 0


def pair_composition(codes, base, step):
    count = len(codes) - step
    if count <= 0:
        return np.zeros(base ** 2)
    return np.bincount(codes[:-step] * base + codes[step:], minlength=base ** 2) / count


def triad_counts(codes, base, step):
    count = len(codes) - 2 * step
    if count <= 0:
        return np.zeros(base ** 3, dtype=int)
    triplets = (codes[:count] * base + codes[step:step + count]) * base + codes[2 * step:]
    return np.bincount(triplets, minlength=base ** 3)


def conjoint_triad(codes, step):
    counts = triad_counts(codes, 7, step)
    return (counts - counts.min()) / max(1, counts.max())


def distribution(groups, length):
    code = []
    for prop in groups:
        for label in range(3):
            positions = np.flatnonzero(prop == label)
            n = len(positions)
            if n:
                cutoffs = np.maximum(1, [1, n // 4, n // 2, 3 * n // 4, n])
                code.extend((positions[cutoffs - 1] + 1) * 130 / length)
            else:
                code.extend([0] * 5)
    return code


def transition(groups, length):
    counts = np.zeros((len(CTD_GROUPS), 3))
    if length > 1:
        pair_types = np.sort(np.stack((groups[:, :-1], groups[:, 1:])), axis=0)
        for i, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            counts[:, i] = ((pair_types[0] == a) & (pair_types[1] == b)).mean(axis=1)
    return counts.ravel()


def geary(codes):
    props = read_table("Geary_AAidx.txt")[1][codes]
    centered = props - props.mean(axis=0)
    denominator = (centered ** 2).sum(axis=0)
    nonconstant = np.ptp(props, axis=0) > 0
    values = np.zeros((props.shape[1], 2))
    for i, lag in enumerate((1, 2)):
        if len(codes) > lag:
            difference = props[lag:] - props[:-lag]
            numerator = (difference ** 2).sum(axis=0)
            values[nonconstant, i] = ((len(codes) - 1) / (2 * (len(codes) - lag))
                                      * numerator[nonconstant] / denominator[nonconstant])
    return values.ravel()


@lru_cache(maxsize=1)
def paac_table():
    alphabet, props = read_table("PAAC.txt")
    standardized = (props - props.mean(axis=0)) / props.std(axis=0)
    distances = ((standardized[:, None] - standardized[None, :]) ** 2).mean(axis=2)
    return [AA_CODES[aa] for aa in alphabet], distances


def pseudo_aac(codes, counts):
    order, distances = paac_table()
    theta = np.array([distances[codes[:-lag], codes[lag:]].mean() if len(codes) > lag else 0
                      for lag in (1, 2, 3)])
    # The original implementation used residue counts in the composition terms.
    return np.r_[counts[order], 0.05 * theta] / (1 + 0.05 * theta.sum())


def build_blocks(sequences, families, width):
    """Compute deterministic float32 feature blocks once for the requested families."""
    blocks = {key: np.zeros((len(sequences), size), dtype=np.float32)
              for key, size in dimensions(width).items() if key in families}
    for row, sequence in enumerate(sequences):
        length = len(sequence)
        if not 1 <= length <= width or set(sequence) - set(AA):
            raise ValueError(f"17-family descriptors require canonical sequences of 1–{width} aa: {sequence}")
        codes = np.array([AA_CODES[aa] for aa in sequence])
        if "AAC" in blocks or "PAAC" in blocks:
            counts = np.bincount(codes, minlength=20)
            if "AAC" in blocks:
                blocks["AAC"][row] = counts / length
            if "PAAC" in blocks:
                blocks["PAAC"][row] = pseudo_aac(codes, counts)
        if {"DDE", "DPC", "CKSAAP"} & blocks.keys():
            pairs = pair_composition(codes, 20, 1)
            if "DDE" in blocks and length > 1:
                blocks["DDE"][row] = (pairs - DDE_MEAN) * np.sqrt(length - 1) / DDE_STD
            if "DPC" in blocks:
                blocks["DPC"][row] = pairs
            if "CKSAAP" in blocks:
                blocks["CKSAAP"][row] = np.concatenate((pairs, pair_composition(codes, 20, 2),
                                                       pair_composition(codes, 20, 3)))
        if {"GAAC", "GDPC", "CKSAAGP", "GTPC"} & blocks.keys():
            group = GROUP_CODE_5[codes]
            if "GAAC" in blocks:
                blocks["GAAC"][row] = np.bincount(group, minlength=5) / length
            if "GDPC" in blocks:
                blocks["GDPC"][row] = pair_composition(group, 5, 1)
            if "CKSAAGP" in blocks:
                blocks["CKSAAGP"][row] = np.concatenate([pair_composition(group, 5, step)
                                                         for step in (1, 2, 3)])
            if "GTPC" in blocks:
                blocks["GTPC"][row] = triad_counts(group, 5, 1) / max(1, length - 2)
        if {"CTriad", "KSCtriad"} & blocks.keys():
            group = GROUP_CODE_7[codes]
            contiguous = conjoint_triad(group, 1)
            if "CTriad" in blocks:
                blocks["CTriad"][row] = contiguous
            if "KSCtriad" in blocks:
                blocks["KSCtriad"][row] = np.r_[contiguous, conjoint_triad(group, 2)]
        if {"CTDD", "CTDT"} & blocks.keys():
            group = CTD_CODES[:, codes]
            if "CTDD" in blocks:
                blocks["CTDD"][row] = distribution(group, length)
            if "CTDT" in blocks:
                blocks["CTDT"][row] = transition(group, length)
        if "Geary" in blocks:
            blocks["Geary"][row] = geary(codes)
        if "Z-scale" in blocks:
            blocks["Z-scale"][row, :length * 5] = Z_SCALE[codes].ravel()
        if "AAindex" in blocks:
            values = read_table("AAindex1.txt")[1][codes].ravel()
            blocks["AAindex"][row, :len(values)] = values
        if "SR" in blocks:
            blocks["SR"][row, np.arange(length) * 20 + codes] = 1
    return blocks


def combine(blocks, families, rows=slice(None)):
    return np.ascontiguousarray(np.concatenate(
        [blocks[key][rows, skip:] for key, skip in feature_slices(families)], axis=1))
