"""Detection metrics and threshold selection.

Conventions used everywhere in this project:
  - Scores: higher = more genuine (a live, real person). A recording passes if score >= threshold.
  - Positive class = ATTACK. Recall is the share of attacks caught, precision is the share of
    rejections that were right.
  - FAR (false acceptance rate) = attacks let in / all attacks.
  - FRR (false rejection rate) = real users refused / all real users.
"""
import math

import numpy as np


def _clean(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def far(attack, threshold: float) -> float:
    attack = _clean(attack)
    return float(np.mean(attack >= threshold)) if len(attack) else math.nan


def frr(genuine, threshold: float) -> float:
    genuine = _clean(genuine)
    return float(np.mean(genuine < threshold)) if len(genuine) else math.nan


def roc_auc(genuine, attack) -> float:
    """Chance that a random genuine recording scores above a random attack (0.5 = guessing)."""
    g, a = _clean(genuine), _clean(attack)
    if not len(g) or not len(a):
        return math.nan
    return float((g[:, None] > a[None]).mean() + 0.5 * (g[:, None] == a[None]).mean())


def curve(genuine, attack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(thresholds, FAR, FRR) at every threshold where something changes."""
    g, a = np.sort(_clean(genuine)), np.sort(_clean(attack))
    t = np.unique(np.concatenate([g, a]))
    t = np.concatenate([[t[0] - 1], (t[:-1] + t[1:]) / 2, [t[-1] + 1]])
    fars = 1 - np.searchsorted(a, t, side="left") / len(a)
    frrs = np.searchsorted(g, t, side="left") / len(g)
    return t, fars, frrs


def eer(genuine, attack) -> tuple[float, float]:
    """(equal error rate, its threshold): where FAR and FRR are closest."""
    if not len(_clean(genuine)) or not len(_clean(attack)):
        return math.nan, math.nan
    t, fars, frrs = curve(genuine, attack)
    i = int(np.argmin(np.abs(fars - frrs)))
    return float((fars[i] + frrs[i]) / 2), float(t[i])


def pick_threshold(genuine, attack=(), strategy: str = "balanced", max_frr: float = 0.05) -> float:
    """Choose a threshold from CALIBRATION scores (never from the test set).

    balanced: smallest average of FAR and FRR. Several thresholds usually tie, so take the
              middle of the widest tied gap, which leaves the most room on both sides.
    max_frr:  refuse at most `max_frr` of real users, whatever that does to attacks. Use it
              when there are no attacks to calibrate on, or when they can't be separated.
    """
    g, a = np.sort(_clean(genuine)), _clean(attack)
    if not len(g):
        raise ValueError("Need genuine recordings to pick a threshold.")
    if strategy == "max_frr":
        lowest_kept = g[int(max_frr * len(g) + 1e-9)]
        below = np.concatenate([g[g < lowest_kept], a[a < lowest_kept]])
        return float((lowest_kept + below.max()) / 2) if len(below) else float(lowest_kept - 0.5)
    if strategy != "balanced":
        raise ValueError(f"Unknown strategy {strategy!r}. Choose balanced or max_frr.")
    if not len(a):
        raise ValueError("The balanced strategy needs attack recordings. Use max_frr instead.")
    edges = np.unique(np.concatenate([g, a]))
    if len(edges) == 1:
        return float(edges[0])
    middles = (edges[:-1] + edges[1:]) / 2
    cost = np.array([far(a, t) + frr(g, t) for t in middles])
    tied = np.flatnonzero(np.isclose(cost, cost.min()))
    return float(middles[tied[np.argmax((edges[1:] - edges[:-1])[tied])]])


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion. Honest for small n, unlike p +/- z*sd."""
    if n == 0:
        return math.nan, math.nan
    p, zz = successes / n, z * z
    mid = (p + zz / (2 * n)) / (1 + zz / n)
    half = z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / (1 + zz / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def decision_metrics(genuine_passed, attack_passed) -> dict:
    """Metrics from yes/no decisions. Positive class = attack."""
    g, a = np.asarray(genuine_passed, dtype=bool), np.asarray(attack_passed, dtype=bool)
    tp, fn = int((~a).sum()), int(a.sum())       # attacks caught / let in
    tn, fp = int(g.sum()), int((~g).sum())       # real users let in / refused
    ratio = lambda x, y: x / y if y else math.nan
    recall, specificity, precision = ratio(tp, tp + fn), ratio(tn, tn + fp), ratio(tp, tp + fp)
    return {
        "n_genuine": len(g), "n_attack": len(a), "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "accuracy": ratio(tp + tn, len(g) + len(a)), "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "far": ratio(fn, tp + fn), "frr": ratio(fp, tn + fp),
        "far_ci": wilson(fn, tp + fn), "frr_ci": wilson(fp, tn + fp),
    }


def detector_metrics(genuine, attack, threshold: float) -> dict:
    """Metrics from scores at a fixed threshold, plus the threshold-free EER and AUC."""
    g, a = _clean(genuine), _clean(attack)
    return {
        **decision_metrics(g >= threshold, a >= threshold),
        "threshold": threshold, "eer": eer(g, a)[0], "auc": roc_auc(g, a),
    }
