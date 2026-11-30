# Final research plan

**Question.** How do disagreement-scoring methods and checkpoint-selection objectives affect humanitarian-label disagreement detection and critical-class recognition?

Use the five mapped CrisisMMD humanitarian categories. Each example is a tweet–image pair. The warning target is inequality of the annotated text and image categories. Complementary content, ambiguous annotations and inconsistent source labels can yield the same target. The study cannot establish factual contradiction, misinformation, or the value of a warning to a real reviewer.

## Evidence for the paper

| Evidence | Scope | Suggested role |
| --- | --- | --- |
| Main v1–v4 history | Three seeds for completed full recipes. v1 has only a quick validation prediction archive, plus full validation histories. v2–v4 have full historical validation and test results. | Show independent baselines, classification, robustness and three-seed learned versus category-head ranking where available. Report seed means and sample SD. Keep historical validation and historical test in separate tables. |
| Branch CPU pilots | One seed, v2 plain and caption swap, both checkpoint objectives. | Show the same-checkpoint warning comparison and the selection trade-off. Plain warning selection raises learned AP from .7981 to .8029 while critical image hits fall from 35/87 to 24/87. Swap selects epoch 2 for both objectives. |
| Branch CUDA/BF16 weighting | One matched seed at the same source commit, recipe, train/dev hashes and device. | At warning epoch 2, weighting raises affected-individuals hits from 25/87 to 35/87 and increases image top-label ECE from .0290 to .0617. Warning AP is .7991 versus .8007. Keep this as a pilot. |
| New offline validation analysis | Fixed, keyed CPU predictions, four score methods, common review fractions, and exact-overlap sensitivity. | Lead with the ranking and review-workload comparison. At 60% workload, the plain classification checkpoint identifies 1,014 annotated disagreements with the label-derived score versus 956 with the learned score. |
| Open questions | GPU category-head rescoring, weighting across additional seeds, reviewer utility and performance on another held-out population. | Describe as unconfirmed. |

## Tables, figures and discussion

1. Give data protocol, version/recipe, model, device, precision, seed support and checkpoint objective. Include the independent text/image pair and identify the historical positional-alignment limitation.
2. Report classification macro-F1 and affected-individuals image precision, recall, F1 and support alongside warning AP/AUROC. Include fixed-threshold F1 and alert rate with precision and recall at matched 50%, 60% and 70% review budgets. Distinguish score-independent classification metrics from warning results.
3. Use the clean precision–recall and matched-review-budget figures. Add a checkpoint comparison with AP and critical recall and a small matched weighting/ECE panel. Keep missing and swap results condition-specific and report the changed label prevalence. Missing-modality warning targets describe the original pair.
4. Explain that label-derived scoring improves ranking at fixed CPU checkpoints, and that a better-ranked warning can coexist with worse critical-class recognition at a different checkpoint. Compare the hybrid’s learned fallback explicitly on missing inputs. A fixed .5 cutoff can produce a high alert rate for diffuse category outputs.
5. Discuss reuse of validation for checkpoint selection, one-seed branch comparisons, exact versus near duplicates, inconsistent labels, and historical runs with weaker provenance. Excluding the 48 matching image rows is a sensitivity check on frozen predictions. It says nothing about training on a deduplicated population.

Main v4 source filters training images against validation and test image content. The saved weights are consistent with a modified training population, while the exact removed rows and raw dataset fingerprint are unavailable. The branch pilot follows the official train/dev membership with annotation and readability filters. Show v4 as a separate historical protocol. Aggregate differences across these protocols do not isolate the effect of weighting, regularization, or filtering.

The applied contribution is the joint analysis of triage ranking, reviewer workload, critical-class recognition, and data integrity on disaster posts. The score formula is an experimental comparator. Preserve producing commits, manifest and archive hashes, selection objectives, explicit class order, and the fixed budget policy. Use the branch archive-only command in the GPU runbook to regenerate derived results. Keep weighting opt-in and use the unweighted v2 recipe as the reference.
