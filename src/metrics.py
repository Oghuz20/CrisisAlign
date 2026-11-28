"""Metrics for the three outputs.

Conflict warning, three scores (higher = caption and image more likely disagree):
    learned  1 - sigmoid(agree head)
    labels   1 - sum_c p_text(c) * p_image(c), from the model's own two label heads
             (same formula as the text+image pair baseline, but inside one model)
    hybrid   learned when the caption or the image is missing (the label heads then have
             no evidence for that modality, the learned head was trained for this case),
             labels otherwise. Missingness is visible at prediction time, so this is a
             fair deployment rule.

Post-level decision (what the system finally does with a post), from the two label heads:
    both not_humanitarian                      -> not_humanitarian
    only one of text / image is relevant       -> the relevant one's class
    same class                                 -> that class
    different classes, one is "other relevant" -> the specific class (the general class
                                                  is a catch-all, the pair is complementary)
    two different specific classes             -> ASK: a person decides
With a missing caption or image the visible input decides alone. The target decision is the
same rule applied to the annotated text and image labels.
"""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

from src.config import CLASSES, CRITICAL_CLASS, GENERAL_CLASS, NOT_RELEVANT_CLASS

CRIT = CLASSES.index(CRITICAL_CLASS)
MISSING_CONDITIONS = ("text_missing", "image_missing")
NOT_RELEVANT = CLASSES.index(NOT_RELEVANT_CLASS)
GENERAL = CLASSES.index(GENERAL_CLASS)
ASK = len(CLASSES)                     # decision code for "ask a person"
DECISIONS = CLASSES + ["ask"]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, y, bins=15):
    """Expected calibration error of the top-class confidence."""
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def class_metrics(logits, y):
    probs = softmax(logits)
    pred = probs.argmax(1)
    labels = list(range(len(CLASSES)))
    return {
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float((pred == y).mean()),
        "critical_recall": float(recall_score(y == CRIT, pred == CRIT, zero_division=0)),
        "ece": ece(probs, y),
        "per_class_f1": dict(zip(CLASSES, f1_score(y, pred, labels=labels, average=None,
                                                   zero_division=0).round(4).tolist())),
    }


def agreement_metrics(conflict_score, agree):
    """conflict_score: higher = more likely that caption and image disagree."""
    conflict = 1 - agree.astype(int)
    pred = (conflict_score > 0.5).astype(int)
    out = {"conflict_f1": float(f1_score(conflict, pred, zero_division=0)),
           "conflict_recall": float(recall_score(conflict, pred, zero_division=0))}
    if 0 < conflict.sum() < len(conflict):
        out["conflict_auroc"] = float(roc_auc_score(conflict, conflict_score))
        out["conflict_ap"] = float(average_precision_score(conflict, conflict_score))
    return out


def warning_scores(out, condition="clean"):
    """The three conflict scores of a multimodal model (see module docstring)."""
    scores = {}
    if "agree" in out:
        scores["warning"] = 1 - 1 / (1 + np.exp(-out["agree"]))
    if "text" in out and "image" in out:
        scores["warning_labels"] = 1 - (softmax(out["text"]) * softmax(out["image"])).sum(1)
        if "warning" in scores:
            scores["warning_hybrid"] = (scores["warning"] if condition in MISSING_CONDITIONS
                                        else scores["warning_labels"])
    return scores


def decide(text_label, image_label, condition="clean"):
    """Post-level decision codes (0..4 = class, ASK = ask a person); see module docstring."""
    t, v = np.asarray(text_label), np.asarray(image_label)
    if condition == "text_missing":
        return v.copy()
    if condition == "image_missing":
        return t.copy()
    t_rel, v_rel = t != NOT_RELEVANT, v != NOT_RELEVANT
    out = np.full(len(t), ASK)
    out[~t_rel & ~v_rel] = NOT_RELEVANT
    out[t_rel & ~v_rel] = t[t_rel & ~v_rel]
    out[~t_rel & v_rel] = v[~t_rel & v_rel]
    both = t_rel & v_rel
    out[both & (t == v)] = t[both & (t == v)]
    out[both & (t != v) & (t == GENERAL)] = v[both & (t != v) & (t == GENERAL)]
    out[both & (t != v) & (v == GENERAL)] = t[both & (t != v) & (v == GENERAL)]
    return out


def decision_metrics(pred, truth):
    """pred, truth: decision codes. Automatic decisions are scored where neither side is ASK."""
    labels = list(range(len(CLASSES)))
    auto = (truth != ASK) & (pred != ASK)
    ask_t, ask_p = truth == ASK, pred == ASK
    res = {
        "macro_f1_with_ask": float(f1_score(truth, pred, labels=labels + [ASK], average="macro",
                                            zero_division=0)),
        "ask_rate": float(ask_p.mean()),
        "true_ask_rate": float(ask_t.mean()),
        "ask_precision": float((ask_p & ask_t).sum() / ask_p.sum()) if ask_p.any() else 0.0,
        "ask_recall": float((ask_p & ask_t).sum() / ask_t.sum()) if ask_t.any() else float("nan"),
        "coverage": float(((truth != ASK) & ~ask_p).sum() / max(1, (truth != ASK).sum())),
        "auto_accuracy": float((pred[auto] == truth[auto]).mean()) if auto.any() else 0.0,
        "auto_macro_f1": float(f1_score(truth[auto], pred[auto], labels=labels, average="macro",
                                        zero_division=0)) if auto.any() else 0.0,
        "critical_recall": float(recall_score(truth == CRIT, pred == CRIT, zero_division=0)),
        "support": {d: int((truth == i).sum()) for i, d in enumerate(DECISIONS)},
    }
    return res


def evaluate_outputs(out, t, condition="clean"):
    """out: dict of logits arrays; t: dict of target arrays. Overall + agree/conflict subsets."""
    res = {}
    for subset, m in (("all", np.ones(len(t["agree"]), bool)),
                      ("agree", t["agree"] == 1), ("conflict", t["agree"] == 0)):
        if not m.any():
            continue
        r = {}
        if "text" in out:
            r["text"] = class_metrics(out["text"][m], t["text_label"][m])
        if "image" in out:
            r["image"] = class_metrics(out["image"][m], t["image_label"][m])
        res[subset] = r
    for name, score in warning_scores(out, condition).items():
        res["all"][name] = agreement_metrics(score, t["agree"])
    if "text" in out and "image" in out:
        res["all"]["decision"] = decision_metrics(
            decide(out["text"].argmax(1), out["image"].argmax(1), condition),
            decide(t["text_label"], t["image_label"]))
    return res
