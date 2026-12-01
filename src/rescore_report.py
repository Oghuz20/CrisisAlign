"""Render validation-only rescoring reports."""
import csv
from importlib.metadata import version
from pathlib import Path

import numpy as np

from src.artifacts import sha256, write_json
from src.config import CLASSES

BUDGETS = (50, 60, 70)


def csv_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(value):
    if value is None:
        return "—"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(render, row)) + " |" for row in rows)]


def label(row):
    return f"{row['recipe']} {row['model']} / {row['objective']} / seed {row['seed']}"


def plot(path, title, xlabel, ylabel, series, x_limits=(0, 1), *, step=False):
    from matplotlib import pyplot as plt

    with plt.rc_context({"svg.hashsalt": "crisisalign-validation", "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(8.4, 5.1), layout="constrained")
        for name, xs, ys in series:
            ax.plot(xs, ys, label=name, drawstyle="steps-pre" if step else "default",
                    marker=None if step else "o", markersize=4)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=x_limits, ylim=(0, 1.02))
        ax.grid(alpha=.25)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -0.38), fontsize=8)
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


def write_report(output, rows, curves, historical, gpu, overlap_record):
    output.mkdir(parents=True)
    csv_table(output / "scores.csv", rows)
    clean = [row for row in rows if row["condition"] == "clean" and row["subset"] == "full"]
    budgets = [
        {**{k: row[k] for k in ("run_id", "recipe", "arm", "seed", "objective", "epoch", "split",
                                "condition", "subset", "method", "rows", "positives")},
         "budget_percent": budget, **{key: row[f"budget_{budget}_{key}"]
                                     for key in ("alerts", "tp", "precision", "recall")}}
        for row in rows for budget in BUDGETS]
    csv_table(output / "review_budgets.csv", budgets)
    if gpu:
        csv_table(output / "gpu_published_metrics.csv", gpu)
    write_json(output / "report_manifest.json", {
        "split": "val", "class_order": CLASSES, "overlap_report": overlap_record,
        "numpy": np.__version__,
        "scikit_learn": version("scikit-learn"), "matplotlib": version("matplotlib"),
        "scorer_sha256": {name: sha256(Path(__file__).with_name(name))
                          for name in ("rescore.py", "rescore_report.py", "metrics.py", "artifacts.py")},
        "num_seeds": len({row["seed"] for row in rows}), "review_budgets_percent": BUDGETS,
        "historical_independent_pair": historical, "gpu_summary_rows": len(gpu),
    })
    plot(output / "precision_recall.svg", "Validation disagreement precision?recall", "Recall", "Precision",
         [(f"{label(row)} / {row['method']}", recall, precision) for row, (recall, precision) in curves],
         step=True)
    comparison = [row for row in clean if row["method"] in ("learned", "label_derived")]
    plot(output / "equal_review_budget.svg", "Disagreement recall at equal review budgets",
         "Fraction of pairs reviewed", "Recall",
         [(f"{label(row)} / {row['method']}", [b / 100 for b in BUDGETS],
           [row[f"budget_{b}_recall"] for b in BUDGETS]) for row in comparison], (.49, .71))
    checkpoint_rows = [row for row in clean if row["method"] == "learned" and row["ap"] is not None]
    if checkpoint_rows:
        plot(output / "checkpoint_tradeoff.svg", "Checkpoint selection and critical image recall",
             "Learned warning AP", "Affected individuals recall",
             [(label(row), [row["ap"]], [row["image_critical_recall"]]) for row in checkpoint_rows],
             (max(0, min(r["ap"] for r in checkpoint_rows) - .015),
              min(1, max(r["ap"] for r in checkpoint_rows) + .015)))

    lines = [
        "# Humanitarian-label disagreement on validation", "",
        "Each row reports one seed. These development examples were also used for checkpoint selection.", "",
        "Learned uses the agreement logit. Label-derived uses the complement of the class-probability "
        "dot product. Hybrid uses learned scores for unavailable inputs. Hard argmax is binary. "
        "AP and AUROC group tied scores. Threshold decisions use strict > 0.5. Review budgets use "
        "floor(fraction × rows) and break ties by lexical (tweet_id, image_id).", "",
        "Classification macro-F1 includes all five classes. Classification ECE uses 15 equal-width bins "
        "of top-class confidence. Bin confidence–accuracy gaps are weighted by occupancy. "
        "Label-derived warnings are ranking scores.", "",
        "## Clean warning scores", "",
        *table(["Run and checkpoint", "Score", "AP", "AUROC", "Precision", "Recall", "F1", "Alerts", "Alert rate"],
               [(label(r), r["method"], *(r[k] for k in ("ap", "auroc", "precision", "recall", "f1",
                                                       "alert_count", "alert_rate"))) for r in clean]),
        "", "## True disagreements found at equal workload", "",
        *table(["Run and checkpoint", "Score", "50%", "60%", "70%"],
               [(label(r), r["method"], *(r[f"budget_{b}_tp"] for b in BUDGETS)) for r in clean]),
        "", "## Classification and checkpoint trade-off", "",
        *table(["Run and checkpoint", "Epoch", "Text macro-F1", "Image macro-F1", "Critical hits/support",
                "Critical precision", "Critical F1", "Image ECE"],
               [(label(r), r["epoch"], r["text_macro_f1"], r["image_macro_f1"],
                 f"{r['image_critical_tp']}/{r['image_critical_support']}", r["image_critical_precision"],
                 r["image_critical_f1"], r["image_ece"]) for r in clean if r["method"] == "learned"]),
    ]
    sensitivity = [r for r in rows if r["subset"] == "without_exact_train_images"]
    if sensitivity:
        lines.extend(["", "## Exact-image-overlap sensitivity", "",
                      *table(["Run and checkpoint", "Score", "Rows", "Prevalence", "AP", "AUROC"],
                             [(label(r), r["method"], r["rows"], r["prevalence"], r["ap"], r["auroc"])
                              for r in sensitivity])])
    if historical:
        lines.extend(["", "## Historical independent text and image pair", "",
                      f"Seed 42, v2 validation. {historical['alignment'].capitalize()}. "
                      f"Soft AP {historical['soft']['ap']:.4f}, soft AUROC {historical['soft']['auroc']:.4f}, "
                      f"hard F1 {historical['hard']['f1']:.4f}. The paired comparisons above use keyed archives."])
    if gpu:
        scored_gpu = [r for r in gpu if r["condition"] == "clean"]
        plot(output / "gpu_weighting_tradeoff.svg", "GPU weighting and image calibration",
             "Image top-label ECE", "Affected individuals recall",
             [(objective, [r["image_ece"] for r in scored_gpu if r["objective"] == objective],
               [r["critical_recall"] for r in scored_gpu if r["objective"] == objective])
              for objective in ("classification", "warning")], (0, .1))
        lines.extend(["", "## Published GPU weighting metrics", "",
                      "Separate summary evidence from the matched CUDA/BF16 seed-42 experiment. "
                      "These rows report the learned head. No GPU logits were used for this table.", "",
                      *table(["Arm and checkpoint", "Epoch", "Subset", "Rows", "AP", "Image macro-F1",
                              "Critical recall", "Critical precision", "Critical F1", "Image ECE"],
                             [(f"{r['arm']} / {r['objective']}", r["epoch"], r["condition"], r["rows"],
                               r["conflict_ap"], r["image_macro_f1"], r["critical_recall"],
                               r["critical_precision"], r["critical_f1"], r.get("image_ece"))
                              for r in gpu])])
    lines.extend(["", "Per-condition results and provenance are in scores.csv. "
                  "Equal-budget precision and recall are in review_budgets.csv.", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")

