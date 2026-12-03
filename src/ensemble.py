"""Two improvements on top of the trained runs. Neither needs training or a GPU.

1. Seed ensemble. The three seeds of each model are combined by averaging their predicted
   probabilities (text and image heads; the agreement head is averaged as a probability too).
   The ensemble is scored with the same metrics as a single run (labels, warnings, post-level
   decision with "ask a person").

2. Critical alert. A post is flagged for the critical class (affected individuals) when the
   larger of P_text(critical) and P_image(critical) reaches a threshold. With a missing caption
   or image only the visible side counts. The target is "the caption or the image is annotated
   as affected individuals". The threshold is chosen on VALIDATION as the highest one that
   reaches a target recall (default 80% and 90%), then applied unchanged to TEST. The alert is
   an extra flag next to the post-level decision: it raises recall on the costliest error at
   the price of more posts to check.

Needs pred_val_*.npz and pred_test_*.npz of every seed (written by src.evaluate). Only the
clean and missing-input conditions are combined: the swap tests pair each post with a random
partner that differs between seeds, so the seeds did not see the same inputs there.

    python -m src.ensemble                      # current experiment, targets 0.8 and 0.9
    python -m src.ensemble --experiment v4      # an earlier experiment's saved predictions
    python -m src.ensemble --targets 0.7 0.85

Writes runs/<experiment>/ensemble/: <model>/eval_{val,test}.json, critical_alert.json,
summary_test.md and summary_test.csv.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import CLASSES, CRITICAL_CLASS, EXPERIMENT, ROOT, RUNS_DIR
from src.data import CONDITIONS
from src.metrics import MISSING_CONDITIONS, decide, decision_metrics, evaluate_outputs, softmax
from src.report import MODELS, SEEDS, fmt, run_id

CRIT = CLASSES.index(CRITICAL_CLASS)
OUT_DIR = RUNS_DIR / "ensemble"
MULTIMODAL = [m for m in MODELS if m.startswith("multimodal")]
PAIR = "text+image pair"
SAME_INPUT = [c for c in CONDITIONS if "swapped" not in c]   # identical inputs for every seed


def load(model, seed, split, cond):
    path = RUNS_DIR / run_id(model, seed, False) / f"pred_{split}_{cond}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: train and evaluate all seeds on {split} first")
    with np.load(path) as z:
        return dict(z)


def ensemble(model, split, cond):
    """Average the seeds' probabilities. Returns (outputs as log-probabilities / logits, targets)."""
    zs = [load(model, s, split, cond) for s in SEEDS]
    targets = {k[2:]: zs[0][k] for k in zs[0] if k.startswith("y_")}
    for z in zs[1:]:
        for k in targets:
            if not np.array_equal(z["y_" + k], targets[k]):
                raise ValueError(f"{model} {split} {cond}: seeds disagree on targets ({k}); "
                                 "their prediction files are not row-aligned")
    out = {}
    for head in ("text", "image"):
        if head in zs[0]:
            out[head] = np.log(np.mean([softmax(z[head]) for z in zs], axis=0) + 1e-12)
    if "agree" in zs[0]:
        p = np.mean([1 / (1 + np.exp(-z["agree"])) for z in zs], axis=0).clip(1e-6, 1 - 1e-6)
        out["agree"] = np.log(p / (1 - p))
    return out, targets


def critical_score(p_text, p_image, cond):
    """Larger critical-class probability of the visible inputs."""
    if cond == "text_missing":
        return p_image[:, CRIT]
    if cond == "image_missing":
        return p_text[:, CRIT]
    return np.maximum(p_text[:, CRIT], p_image[:, CRIT])


def critical_truth(t):
    return (t["text_label"] == CRIT) | (t["image_label"] == CRIT)


def threshold_for(score, truth, target):
    """Highest threshold whose alerts reach `target` recall on these rows."""
    pos = np.sort(score[truth])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[max(k, 1) - 1])


def alert_metrics(flag, truth):
    tp = int((flag & truth).sum())
    return {"recall": tp / max(1, int(truth.sum())), "precision": tp / max(1, int(flag.sum())),
            "alerts": int(flag.sum()), "alert_rate": float(flag.mean()), "positives": int(truth.sum())}


def probabilities(model, split, cond):
    """Text and image class probabilities of the model's ensemble (pair: two separate models)."""
    if model == PAIR:
        (t, tt), (v, _) = ensemble("text", split, cond), ensemble("image", split, cond)
        return np.exp(t["text"]), np.exp(v["image"]), tt
    out, t = ensemble(model, split, cond)
    return np.exp(out["text"]), np.exp(out["image"]), t


def single_seed_rows(split):
    rows = []
    for model in MODELS:
        for seed in SEEDS:
            path = RUNS_DIR / run_id(model, seed, False) / f"eval_{split}.json"
            if path.exists():
                rows += flatten(json.loads(path.read_text()), model, "single seed")
    return rows


def flatten(res, model, kind):
    rows = []
    for cond in SAME_INPUT:
        r = res.get(cond, {}).get("all", {})
        row = {"model": model, "kind": kind, "condition": cond}
        for head in ("text", "image"):
            if head in r:
                row[f"{head}_f1"] = r[head]["macro_f1"]
                row[f"{head}_critical_recall"] = r[head]["critical_recall"]
                row[f"{head}_ece"] = r[head]["ece"]
        if "warning_labels" in r:
            row["labels_auroc"] = r["warning_labels"].get("conflict_auroc", np.nan)
        if "decision" in r:
            row["decision_f1"] = r["decision"]["macro_f1_with_ask"]
            row["ask_rate"] = r["decision"]["ask_rate"]
            row["auto_accuracy"] = r["decision"]["auto_accuracy"]
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", type=float, nargs="+", default=[0.8, 0.9],
                   help="recall targets for the critical alert, reached on validation")
    p.add_argument("--experiment", default=EXPERIMENT, help="runs/<experiment>/ to read, e.g. v4")
    a = p.parse_args()
    global RUNS_DIR, OUT_DIR
    RUNS_DIR = ROOT / "runs" / a.experiment
    OUT_DIR = RUNS_DIR / "ensemble"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Seed ensemble, scored on validation and test
    ens_rows = []
    for model in MODELS:
        for split in ("val", "test"):
            res = {}
            for cond in SAME_INPUT:
                out, t = ensemble(model, split, cond)
                res[cond] = evaluate_outputs(out, t, cond)
            (OUT_DIR / model).mkdir(exist_ok=True)
            (OUT_DIR / model / f"eval_{split}.json").write_text(json.dumps(res, indent=1))
            if split == "test":
                ens_rows += flatten(res, model, "ensemble")
        print(f"ensemble {model}: done")
    for split in ("test",):
        for cond in SAME_INPUT:            # pair baseline: text ensemble + image ensemble
            pt, pv, t = probabilities(PAIR, split, cond)
            d = decision_metrics(decide(pt.argmax(1), pv.argmax(1), cond),
                                 decide(t["text_label"], t["image_label"]))
            ens_rows.append({"model": PAIR, "kind": "ensemble", "condition": cond,
                             "decision_f1": d["macro_f1_with_ask"], "ask_rate": d["ask_rate"],
                             "auto_accuracy": d["auto_accuracy"]})

    # 2. Critical alert: thresholds from clean validation, scored on test
    alerts = {"targets": a.targets, "rule": "max(P_text, P_image) of the critical class >= "
              "threshold; threshold chosen on clean validation", "models": {}}
    alert_rows = []
    for model in MULTIMODAL + [PAIR]:
        pt, pv, t = probabilities(model, "val", "clean")
        thresholds = {str(x): threshold_for(critical_score(pt, pv, "clean"), critical_truth(t), x)
                      for x in a.targets}
        entry = {"thresholds": thresholds, "test": {}}
        for cond in SAME_INPUT:
            pt, pv, t = probabilities(model, "test", cond)
            truth, score = critical_truth(t), critical_score(pt, pv, cond)
            visible_t = np.zeros(len(truth), bool) if cond == "text_missing" else pt.argmax(1) == CRIT
            visible_v = np.zeros(len(truth), bool) if cond == "image_missing" else pv.argmax(1) == CRIT
            entry["test"][cond] = {"argmax": alert_metrics(visible_t | visible_v, truth)}
            for x, thr in thresholds.items():
                entry["test"][cond][x] = alert_metrics(score >= thr, truth)
            for setting, m in entry["test"][cond].items():
                alert_rows.append({"model": model, "condition": cond, "setting": setting,
                                   "threshold": thresholds.get(setting, np.nan), **m})
        alerts["models"][model] = entry
    (OUT_DIR / "critical_alert.json").write_text(json.dumps(alerts, indent=1))

    # Summary
    single = pd.DataFrame(single_seed_rows("test"))
    ens = pd.DataFrame(ens_rows)
    cols = ["text_f1", "image_f1", "image_critical_recall", "labels_auroc", "decision_f1",
            "ask_rate", "auto_accuracy"]
    s_clean = single[single["condition"] == "clean"]
    e_clean = ens[ens["condition"] == "clean"].set_index("model")
    order = [m for m in [PAIR] + list(MODELS) if m in set(e_clean.index)]
    comp = []
    for model in order:
        for c in cols:
            if c in e_clean.columns and pd.notna(e_clean.loc[model].get(c, np.nan)):
                g = s_clean.loc[s_clean["model"] == model, c].dropna() if c in s_clean else []
                comp.append({"model": model, "metric": c,
                             "single seed (mean ± sd)": fmt(g) if len(g) else "",
                             "ensemble": round(float(e_clean.loc[model, c]), 4)})
    comp = pd.DataFrame(comp)
    stress = (ens.pivot_table(index="model", columns="condition", values="decision_f1")
              .reindex(index=order, columns=SAME_INPUT).dropna(how="all").round(4))
    al = pd.DataFrame(alert_rows)
    al_clean = (al[al["condition"] == "clean"]
                .assign(threshold=lambda d: d["threshold"].round(4), recall=lambda d: d["recall"].round(3),
                        precision=lambda d: d["precision"].round(3),
                        alert_rate=lambda d: d["alert_rate"].round(3))
                [["model", "setting", "threshold", "recall", "precision", "alerts", "alert_rate",
                  "positives"]])
    al_missing = (al[al["condition"].isin(MISSING_CONDITIONS)]
                  .pivot_table(index=["model", "setting"], columns="condition", values="recall")
                  .round(3))
    comp.to_csv(OUT_DIR / "summary_test.csv", index=False)
    al.to_csv(OUT_DIR / "critical_alert_test.csv", index=False)
    text = [f"# Seed ensemble and critical alert on test (experiment {a.experiment})", "",
            f"Ensemble: probabilities of seeds {', '.join(map(str, SEEDS))} averaged. Critical "
            "alert thresholds chosen on clean validation; test is scored once with them.", "",
            "## Clean test: single seeds vs ensemble", "", comp.to_string(index=False), "",
            "## Stress tests: post-level decision macro-F1 (with ask), ensemble", "",
            stress.to_string(), "",
            "## Critical alert on clean test (affected individuals in caption or image)", "",
            "argmax: alert when either head predicts the critical class (no threshold). "
            "0.8 / 0.9: threshold reaching that recall on validation.", "",
            al_clean.to_string(index=False), "",
            "## Critical alert recall with a missing input (same thresholds)", "",
            al_missing.to_string()]
    (OUT_DIR / "summary_test.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    print(f"\nSaved {OUT_DIR.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
