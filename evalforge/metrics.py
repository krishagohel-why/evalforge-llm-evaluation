"""Metrics for comparing automated checker labels with human labels."""
from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_recall_fscore_support

def calculate_metrics(predictions, human_labels):
    """Return binary classification and agreement metrics.

    Labels must be the strings 'pass' or 'fail'.
    """
    if len(predictions) != len(human_labels):
        raise ValueError("predictions and human_labels must have the same length")
    if not predictions:
        return {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0,
            "f1": 0.0, "cohen_kappa": 0.0, "pass_rate": 0.0,
            "sample_count": 0
        }

    allowed = {"pass", "fail"}
    if not set(predictions).issubset(allowed) or not set(human_labels).issubset(allowed):
        raise ValueError("Labels must be 'pass' or 'fail'")

    precision, recall, f1, _ = precision_recall_fscore_support(
        human_labels, predictions, pos_label="pass", average="binary", zero_division=0
    )
    kappa = cohen_kappa_score(human_labels, predictions, labels=["fail", "pass"])
    if kappa != kappa:  # sklearn returns NaN when agreement is undefined
        kappa = 0.0

    return {
        "accuracy": round(float(accuracy_score(human_labels, predictions)), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "cohen_kappa": round(float(kappa), 4),
        "pass_rate": round(predictions.count("pass") / len(predictions), 4),
        "sample_count": len(predictions)
    }
