"""Validation-only metrics and pair checks for the routing pilot."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.config import CLASSES, CRITICAL_CLASS
from src.data import CONDITIONS
from src.metrics import agreement_metrics, class_metrics, warning_scores
from src.routing_data import digest, identity, read_json

IDENTITIES = ("tweet_id", "image_id", "donor_tweet_id", "donor_image_id")
HEADS = ("text", "image")
TARGETS = ("text_label", "image_label", "agree")
BUDGETS = (50, 60, 70)
CRITICAL = CLASSES.index(CRITICAL_CLASS)


def classification(logits, y):
    result = class_metrics(logits, y)
    pred = logits.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=range(len(CLASSES)), zero_division=0)
    result.update(critical_precision=float(precision[CRITICAL]), critical_f1=float(f1[CRITICAL]),
                  critical_tp=int(((y == CRITICAL) & (pred == CRITICAL)).sum()),
                  critical_support=int(support[CRITICAL]),
                  confusion_matrix=confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist())
    return result


def review_budgets(score, truth, tweet, image):
    order = np.lexsort((image, tweet, -score))
    return {str(p): {"alerts": (n := len(truth) * p // 100),
                     "tp": (tp := int(truth[order[:n]].sum())),
                     "precision": tp / max(n, 1), "recall": tp / max(int(truth.sum()), 1)}
            for p in BUDGETS}


def measure(arrays, condition):
    truth = arrays["y_agree"] == 0
    outs = {k: arrays[k] for k in (*HEADS, "agree")}
    result = {h: classification(outs[h], arrays[f"y_{h}_label"]) for h in HEADS}
    for name, mask in (("agree", ~truth), ("conflict", truth)):
        result["image"][f"{name}_macro_f1"] = float(f1_score(
            arrays["y_image_label"][mask], outs["image"][mask].argmax(1),
            labels=range(len(CLASSES)), average="macro", zero_division=0)) if mask.any() else None
    result["disagreements"] = int(truth.sum())
    for method, score in warning_scores(outs, condition).items():
        alert = score > .5
        result[method] = {**agreement_metrics(score, arrays["y_agree"]),
                          "precision": int((alert & truth).sum()) / max(1, int(alert.sum())),
                          "alerts": int(alert.sum()), "alert_rate": float(alert.mean()),
                          "budgets": review_budgets(score, truth, arrays["tweet_id"], arrays["image_id"])}
    return result


def prediction_arrays(base, frame, outs, targets, checkpoint_sha256, data_sha256):
    from src.data import LABEL_ID

    arrays = {**outs, **{f"y_{k}": v for k, v in targets.items()},
              **{k: frame[k].to_numpy(dtype=str) for k in IDENTITIES},
              **{k: frame[k].to_numpy(dtype=bool) for k in ("has_text", "has_image")},
              "class_order": np.asarray(CLASSES), "checkpoint_sha256": np.asarray(checkpoint_sha256),
              "data_sha256": np.asarray(data_sha256)}
    for k in TARGETS:
        original = base[k] if k == "agree" else base[k].map(LABEL_ID)
        expected = frame[k] if k == "agree" else frame[k].map(LABEL_ID)
        arrays[f"original_{k}"] = original.to_numpy(dtype=int)
        if not np.array_equal(arrays[f"y_{k}"], expected.to_numpy(dtype=int)):
            raise ValueError(f"Prediction loader targets differ from {k}")
    return arrays


def verify_pair(left, right):
    fields = (*IDENTITIES, "has_text", "has_image", "class_order", "data_sha256",
              *(f"y_{k}" for k in TARGETS), *(f"original_{k}" for k in TARGETS))
    ids = list(zip(left["tweet_id"], left["image_id"]))
    if len(ids) != len(set(ids)) or any(not t or not i for t, i in ids):
        raise ValueError("Missing or duplicate row IDs")
    if not np.array_equal(left["class_order"], CLASSES) or any(
            not np.array_equal(left[key], right[key]) for key in fields):
        raise ValueError("Validation identities, targets, donors or manifest differ between arms")


def loaded_pair(control, treatment, expected_data, expected_preflight, expected_rows, expected_seed):
    rows = []
    for path, route in ((control, "fused"), (treatment, "image_first")):
        fit = read_json(path / "training.json")
        check = read_json(path / "validation" / "manifest.json")
        if (fit["config"]["image_head_routing"] != route or fit["config"]["seed"] != expected_seed or
                fit["preflight_sha256"] != expected_preflight or
                fit["data_sha256"] != expected_data or
                fit["config_sha256"] != identity(fit["config"]) or
                check["data_sha256"] != expected_data or check["split"] != "val" or
                check["training_manifest_sha256"] != digest(path / "training.json") or
                check["checkpoint_sha256"] != fit["checkpoint_sha256"] or
                fit["checkpoint_sha256"] != digest(path / "best.pt") or
                fit["history_sha256"] != digest(path / "history.csv") or
                set(check["predictions"]) != set(CONDITIONS)):
            raise ValueError(f"Run provenance mismatch: {path}")
        rows.append((path, fit, check))
    (_, a, _), (_, b, _) = rows
    if ({k: v for k, v in a["config"].items() if k != "image_head_routing"} !=
            {k: v for k, v in b["config"].items() if k != "image_head_routing"} or
            a["initial_state_sha256"] != b["initial_state_sha256"]):
        raise ValueError("Matched training configurations or initial weights differ")
    result = {}
    for cond in CONDITIONS:
        pair = []
        for path, fit, check in rows:
            file = path / "validation" / f"pred_val_{cond}.npz"
            if digest(file) != check["predictions"][cond]:
                raise ValueError(f"Prediction hash differs: {file}")
            with np.load(file, allow_pickle=False) as loaded:
                arrays = dict(loaded)
            if (arrays["checkpoint_sha256"].item() != fit["checkpoint_sha256"] or
                    arrays["data_sha256"].item() != expected_data or
                    len(arrays["tweet_id"]) != expected_rows or
                    any(arrays[h].shape != (expected_rows, len(CLASSES)) for h in HEADS) or
                    arrays["agree"].shape != (expected_rows,) or
                    any(not np.isfinite(arrays[h]).all() for h in (*HEADS, "agree"))):
                raise ValueError(f"Prediction schema or provenance mismatch: {file}")
            for head in HEADS:
                available = arrays[f"has_{head}"]
                if available.shape != (expected_rows,) or not np.all(available == (cond != f"{head}_missing")):
                    raise ValueError(f"Prediction availability differs from the condition: {file}")
            if not np.array_equal(arrays["y_agree"], arrays["y_text_label"] == arrays["y_image_label"]):
                raise ValueError(f"Inconsistent disagreement targets: {file}")
            pair.append(arrays)
        verify_pair(*pair)
        result[cond] = {name: measure(arrays, cond) for name, arrays in zip(("control", "treatment"), pair)}
    return result


def endpoints(result):
    return {"image_conflict_f1": result["image"]["conflict_macro_f1"],
            "image_f1": result["image"]["macro_f1"], "text_f1": result["text"]["macro_f1"],
            "image_ece": result["image"]["ece"], "critical_f1": result["image"]["critical_f1"],
            "critical_precision": result["image"]["critical_precision"],
            "critical_hits": result["image"]["critical_tp"],
            "label_ap": result["warning_labels"]["conflict_ap"],
            "label_auroc": result["warning_labels"]["conflict_auroc"],
            "budget60_hits": result["warning_labels"]["budgets"]["60"]["tp"]}


def differences(result):
    a, b = (endpoints(result["clean"][arm]) for arm in ("control", "treatment"))
    return {name: b[name] - a[name] for name in a}


def decision(pairs):
    """Apply the policy frozen in the English runbook."""
    d = {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]}
    safeguards = {"label_ap": .003, "label_auroc": .003, "text_f1": .005}
    if len(pairs) == 1:
        return ("continue" if d["image_conflict_f1"] > 0 and d["image_f1"] > 0 and
                all(d[k] >= -2 * limit - 1e-12 for k, limit in safeguards.items()) and
                d["image_ece"] <= .020 + 1e-12 else "stop after pilot")
    if len(pairs) != 3:
        raise ValueError("A decision requires the seed-42 pilot or all three matched seeds")
    primary = (d["image_conflict_f1"] >= .010 - 1e-12 and d["image_f1"] >= .005 - 1e-12 and
               sum(p["image_conflict_f1"] > 0 and p["image_f1"] > 0 for p in pairs) >= 2)
    operational = (d["critical_f1"] >= .020 - 1e-12 and d["critical_hits"] >= 3 and
                   d["critical_precision"] >= -.020 - 1e-12) or (
                   d["budget60_hits"] >= 8 and d["critical_f1"] >= -1e-12)
    safe = all(d[k] >= -limit - 1e-12 for k, limit in safeguards.items()) and d["image_ece"] <= .010 + 1e-12
    return "meets success criteria" if primary and operational and safe else "does not meet success criteria"
