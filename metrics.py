"""Classification metrics shared by both training scripts.

For ordinal labels (sentiment 1-5, CEFR levels, essay scores) quadratic weighted kappa
(QWK) is reported next to accuracy, because it penalises predictions by how far they
are from the true class.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score


def classification_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "adjacent_accuracy": float((np.abs(y_true - y_pred) <= 1).mean()),
    }


def print_report(y_true, y_pred, label_names: list[str]) -> None:
    print(classification_report(y_true, y_pred, labels=list(range(len(label_names))),
                                target_names=label_names, zero_division=0))
