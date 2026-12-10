"""Published RAM-H1200 results for SvdH BE scoring on the test split (Yang et al., arXiv:2605.05616v2).

Only the two reference baselines drawn in the thesis figures: ResNet (ResNet-34, the same backbone as the final
model) and MedMamba (the best QWK in the benchmark). Every value is copied from the paper; the figures only derive
recall and precision per grade from the confusion matrices, which reproduces the paper's Table 25 (see
tests/test_figures.py).
"""

from __future__ import annotations

SOURCE = 'Yang dkk. (2026), arXiv:2605.05616v2'
MODELS = ('ResNet', 'MedMamba')
CLASSES = (0, 1, 2, 3, 5)

# Table 4 (BE, test split, one run per model, seed 2026)
TABLE4: dict[str, dict[str, float]] = {
    'ResNet': {'qwk': 0.4408, 'mae_svdh': 0.3904, 'bacc5': 0.3587, 'acc': 0.6971, 'w1_acc': 0.9281,
               'pn_sen': 0.3700, 'pn_acc': 0.7378},
    'MedMamba': {'qwk': 0.4522, 'mae_svdh': 0.3961, 'bacc5': 0.3491, 'acc': 0.7013, 'w1_acc': 0.9211,
                 'pn_sen': 0.3873, 'pn_acc': 0.7472},
}  # fmt: skip

# Figure 5: confusion matrices, rows = ground truth 0,1,2,3,5, columns = prediction 0,1,2,3,5 (4272 joints)
CONFUSION: dict[str, list[list[int]]] = {
    'ResNet': [
        [2724, 356, 33, 3, 2],
        [504, 194, 16, 2, 1],
        [209, 105, 26, 6, 5],
        [5, 15, 2, 2, 1],
        [8, 8, 6, 9, 30],
    ],
    'MedMamba': [
        [2746, 306, 53, 8, 5],
        [491, 182, 38, 1, 5],
        [211, 93, 39, 4, 4],
        [3, 11, 7, 1, 3],
        [3, 9, 12, 9, 28],
    ],
}

# Table 23: QWK per joint. The dataset's joint codes (JOINTS) follow the paper's column order (JOINT_LABELS).
JOINTS = ('R', 'U', 'IP', 'L', 'MCP-T', 'MCP-I', 'MCP-M', 'MCP-R', 'MCP-S', 'CMC-T',
          'PIP-I', 'PIP-M', 'PIP-R', 'PIP-S', 'S', 'Tm')  # fmt: skip
JOINT_LABELS = ('Radius', 'Ulna', 'IP', 'Lu', 'MCP-T', 'MCP-I', 'MCP-M', 'MCP-R', 'MCP-S', 'CMC-T',
                'PIP-I', 'PIP-M', 'PIP-R', 'PIP-S', 'Sca', 'Tr')  # fmt: skip
QWK_PER_JOINT: dict[str, tuple[float, ...]] = {
    'ResNet': (0.3032, 0.5499, 0.0490, 0.6623, 0.3796, 0.6758, 0.5981, 0.3030,
               0.5228, 0.1367, 0.3301, 0.5011, 0.3573, 0.2093, 0.3063, 0.2069),
    'MedMamba': (0.3364, 0.5497, 0.1908, 0.6781, 0.5138, 0.7087, 0.5275, 0.3214,
                 0.3629, 0.2801, 0.4392, 0.5045, 0.3188, 0.1936, 0.3622, 0.2331),
}  # fmt: skip

# Table 33: hand-level total BE score (sum of the 16 joint grades, 267 test hands, ground-truth ROI crops)
HAND_TOTAL_BE: dict[str, dict[str, float]] = {
    'ResNet': {'mae': 3.6929, 'pearson_r': 0.7616},
    'MedMamba': {'mae': 3.6854, 'pearson_r': 0.7554},
}


def recall_precision(cm: list[list[int]]) -> tuple[list[float], list[float]]:
    """Recall and precision per class from a confusion matrix (NaN when undefined)."""
    k = len(cm)
    rows = [sum(r) for r in cm]
    cols = [sum(cm[i][j] for i in range(k)) for j in range(k)]
    rec = [cm[i][i] / rows[i] if rows[i] else float('nan') for i in range(k)]
    prec = [cm[j][j] / cols[j] if cols[j] else float('nan') for j in range(k)]
    return rec, prec
