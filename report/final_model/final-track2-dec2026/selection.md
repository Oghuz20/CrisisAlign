# Frozen validation selection

Selected reference at classification epoch 4.
One seed (42). Warning checkpoints are retained as comparisons.

Available. Legacy training did not attest its tokenizer revision if recorded as null.

| Arm | Label AP | AUROC | True positives at 50/60/70% | Text macro-F1 | Image macro-F1 | Critical P/R/F1 | Image ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | 0.8430 | 0.8292 | 893/1007/1100 | 0.7020 | 0.6729 | 0.4737/0.4138/0.4417 | 0.0330 |
| weighted | 0.8361 | 0.8247 | 882/1004/1097 | 0.7019 | 0.6898 | 0.4598/0.4598/0.4598 | 0.0363 |
| reference | 0.8299 | 0.8179 | 887/1006/1093 | 0.7008 | 0.6844 | 0.5667/0.3908/0.4626 | 0.0200 |

## Guardrail decisions

- control against reference — image_macro_f1 drop exceeds .01, critical precision drop exceeds .05, image_critical_f1 decreased.
- weighted against control — label-derived AP gain below .005, budget_60_tp decreased.
- weighted against reference — critical precision drop exceeds .05, image_critical_f1 decreased, budget_60_tp decreased.
