"""The proposal's metrics, per test generator. AI-generated is the positive class."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ror.data import FAKE, REAL


def tpr_at_5fpr(labels, probs):
    """Share of AI images caught when the cutoff is set so 5% of THIS test set's real images are flagged.

    The cutoff comes from the test set itself, so this is a ranking metric like AUC, not an accuracy.
    """
    return (probs[labels == FAKE] > np.quantile(probs[labels == REAL], 0.95)).mean() * 100


def score(labels, probs, cutoff=0.5):
    pred = probs > cutoff
    real_acc, fake_acc = (pred[labels == REAL] == REAL).mean() * 100, (pred[labels == FAKE] == FAKE).mean() * 100
    return {
        "acc": (pred == labels).mean() * 100,
        "real_acc": real_acc,
        "fake_acc": fake_acc,
        "bal_acc": (real_acc + fake_acc) / 2,
        "ap": average_precision_score(labels, probs) * 100,
        "auc": roc_auc_score(labels, probs) * 100,
        "tpr_at_5fpr": tpr_at_5fpr(labels, probs),
    }
