# Humanitarian-label disagreement on validation

Each row reports one seed. These development examples were also used for checkpoint selection.

Learned uses the agreement logit. Label-derived uses the complement of the class-probability dot product. Hybrid uses learned scores for unavailable inputs. Hard argmax is binary. AP and AUROC group tied scores. Threshold decisions use strict > 0.5. Review budgets use floor(fraction × rows) and break ties by lexical (tweet_id, image_id).

Classification macro-F1 includes all five classes. Classification ECE uses 15 equal-width bins of top-class confidence. Bin confidence–accuracy gaps are weighted by occupancy. Label-derived warnings are ranking scores.

## Clean warning scores

| Run and checkpoint | Score | AP | AUROC | Precision | Recall | F1 | Alerts | Alert rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | learned | 0.7981 | 0.7731 | 0.7034 | 0.8029 | 0.7499 | 1396 | 0.6241 |
| multimodal / classification / seed 42 | label_derived | 0.8359 | 0.8244 | 0.7121 | 0.8880 | 0.7904 | 1525 | 0.6817 |
| multimodal / classification / seed 42 | hybrid | 0.8359 | 0.8244 | 0.7121 | 0.8880 | 0.7904 | 1525 | 0.6817 |
| multimodal / classification / seed 42 | hard_argmax | 0.7144 | 0.7436 | 0.7592 | 0.7890 | 0.7739 | 1271 | 0.5682 |
| multimodal / warning / seed 42 | learned | 0.8029 | 0.7807 | 0.7046 | 0.8250 | 0.7601 | 1432 | 0.6401 |
| multimodal / warning / seed 42 | label_derived | 0.8446 | 0.8288 | 0.7017 | 0.8945 | 0.7865 | 1559 | 0.6969 |
| multimodal / warning / seed 42 | hybrid | 0.8446 | 0.8288 | 0.7017 | 0.8945 | 0.7865 | 1559 | 0.6969 |
| multimodal / warning / seed 42 | hard_argmax | 0.7190 | 0.7490 | 0.7636 | 0.7948 | 0.7788 | 1273 | 0.5691 |
| multimodal_swap0.25 / classification / seed 42 | learned | 0.7968 | 0.7765 | 0.6880 | 0.8528 | 0.7616 | 1516 | 0.6777 |
| multimodal_swap0.25 / classification / seed 42 | label_derived | 0.8401 | 0.8249 | 0.6924 | 0.9019 | 0.7834 | 1593 | 0.7121 |
| multimodal_swap0.25 / classification / seed 42 | hybrid | 0.8401 | 0.8249 | 0.6924 | 0.9019 | 0.7834 | 1593 | 0.7121 |
| multimodal_swap0.25 / classification / seed 42 | hard_argmax | 0.6995 | 0.7286 | 0.7374 | 0.8013 | 0.7680 | 1329 | 0.5941 |
| multimodal_swap0.25 / warning / seed 42 | learned | 0.7968 | 0.7765 | 0.6880 | 0.8528 | 0.7616 | 1516 | 0.6777 |
| multimodal_swap0.25 / warning / seed 42 | label_derived | 0.8401 | 0.8249 | 0.6924 | 0.9019 | 0.7834 | 1593 | 0.7121 |
| multimodal_swap0.25 / warning / seed 42 | hybrid | 0.8401 | 0.8249 | 0.6924 | 0.9019 | 0.7834 | 1593 | 0.7121 |
| multimodal_swap0.25 / warning / seed 42 | hard_argmax | 0.6995 | 0.7286 | 0.7374 | 0.8013 | 0.7680 | 1329 | 0.5941 |

## True disagreements found at equal workload

| Run and checkpoint | Score | 50% | 60% | 70% |
| --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | learned | 835 | 956 | 1052 |
| multimodal / classification / seed 42 | label_derived | 883 | 1014 | 1098 |
| multimodal / classification / seed 42 | hybrid | 883 | 1014 | 1098 |
| multimodal / classification / seed 42 | hard_argmax | 849 | 973 | 1031 |
| multimodal / warning / seed 42 | learned | 838 | 958 | 1060 |
| multimodal / warning / seed 42 | label_derived | 898 | 1013 | 1097 |
| multimodal / warning / seed 42 | hybrid | 898 | 1013 | 1097 |
| multimodal / warning / seed 42 | hard_argmax | 856 | 977 | 1033 |
| multimodal_swap0.25 / classification / seed 42 | learned | 835 | 955 | 1062 |
| multimodal_swap0.25 / classification / seed 42 | label_derived | 885 | 1002 | 1095 |
| multimodal_swap0.25 / classification / seed 42 | hybrid | 885 | 1002 | 1095 |
| multimodal_swap0.25 / classification / seed 42 | hard_argmax | 824 | 984 | 1029 |
| multimodal_swap0.25 / warning / seed 42 | learned | 835 | 955 | 1062 |
| multimodal_swap0.25 / warning / seed 42 | label_derived | 885 | 1002 | 1095 |
| multimodal_swap0.25 / warning / seed 42 | hybrid | 885 | 1002 | 1095 |
| multimodal_swap0.25 / warning / seed 42 | hard_argmax | 824 | 984 | 1029 |

## Classification and checkpoint trade-off

| Run and checkpoint | Epoch | Text macro-F1 | Image macro-F1 | Critical hits/support | Critical precision | Critical F1 | Image ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | 3 | 0.6948 | 0.6757 | 35/87 | 0.4667 | 0.4321 | 0.0328 |
| multimodal / warning / seed 42 | 2 | 0.6964 | 0.6698 | 24/87 | 0.5455 | 0.3664 | 0.0411 |
| multimodal_swap0.25 / classification / seed 42 | 2 | 0.6922 | 0.6572 | 22/87 | 0.5789 | 0.3520 | 0.0363 |
| multimodal_swap0.25 / warning / seed 42 | 2 | 0.6922 | 0.6572 | 22/87 | 0.5789 | 0.3520 | 0.0363 |

## Exact-image-overlap sensitivity

| Run and checkpoint | Score | Rows | Prevalence | AP | AUROC |
| --- | --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | learned | 2189 | 0.5455 | 0.7982 | 0.7746 |
| multimodal / classification / seed 42 | label_derived | 2189 | 0.5455 | 0.8355 | 0.8247 |
| multimodal / classification / seed 42 | hybrid | 2189 | 0.5455 | 0.8355 | 0.8247 |
| multimodal / classification / seed 42 | hard_argmax | 2189 | 0.5455 | 0.7136 | 0.7438 |
| multimodal / warning / seed 42 | learned | 2189 | 0.5455 | 0.8038 | 0.7828 |
| multimodal / warning / seed 42 | label_derived | 2189 | 0.5455 | 0.8437 | 0.8289 |
| multimodal / warning / seed 42 | hybrid | 2189 | 0.5455 | 0.8437 | 0.8289 |
| multimodal / warning / seed 42 | hard_argmax | 2189 | 0.5455 | 0.7177 | 0.7484 |
| multimodal_swap0.25 / classification / seed 42 | learned | 2189 | 0.5455 | 0.7979 | 0.7788 |
| multimodal_swap0.25 / classification / seed 42 | label_derived | 2189 | 0.5455 | 0.8401 | 0.8255 |
| multimodal_swap0.25 / classification / seed 42 | hybrid | 2189 | 0.5455 | 0.8401 | 0.8255 |
| multimodal_swap0.25 / classification / seed 42 | hard_argmax | 2189 | 0.5455 | 0.6990 | 0.7291 |
| multimodal_swap0.25 / warning / seed 42 | learned | 2189 | 0.5455 | 0.7979 | 0.7788 |
| multimodal_swap0.25 / warning / seed 42 | label_derived | 2189 | 0.5455 | 0.8401 | 0.8255 |
| multimodal_swap0.25 / warning / seed 42 | hybrid | 2189 | 0.5455 | 0.8401 | 0.8255 |
| multimodal_swap0.25 / warning / seed 42 | hard_argmax | 2189 | 0.5455 | 0.6990 | 0.7291 |

## Historical independent text and image pair

Seed 42, v2 validation. Positional only; archives do not contain stable row ids. Soft AP 0.8248, soft AUROC 0.8173, hard F1 0.7776. The paired comparisons above use keyed archives.

## Published GPU weighting metrics

Separate summary evidence from the matched CUDA/BF16 seed-42 experiment. These rows report the learned head. No GPU logits were used for this table.

| Arm and checkpoint | Epoch | Subset | Rows | AP | Image macro-F1 | Critical recall | Critical precision | Critical F1 | Image ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unweighted / classification | 4 | clean | 2237 | 0.7876 | 0.6844 | 0.3908 | 0.5667 | 0.4626 | 0.0200 |
| unweighted / classification | 4 | clean_without_exact_images | 2189 | 0.7873 | 0.6827 | 0.3882 | 0.5593 | 0.4583 | — |
| unweighted / warning | 2 | clean | 2237 | 0.7991 | 0.6590 | 0.2874 | 0.5208 | 0.3704 | 0.0290 |
| unweighted / warning | 2 | clean_without_exact_images | 2189 | 0.7997 | 0.6532 | 0.2706 | 0.5000 | 0.3511 | — |
| capped-sqrt / classification | 4 | clean | 2237 | 0.7903 | 0.6909 | 0.4943 | 0.4574 | 0.4751 | 0.0394 |
| capped-sqrt / classification | 4 | clean_without_exact_images | 2189 | 0.7903 | 0.6880 | 0.4824 | 0.4505 | 0.4659 | — |
| capped-sqrt / warning | 2 | clean | 2237 | 0.8007 | 0.6853 | 0.4023 | 0.5556 | 0.4667 | 0.0617 |
| capped-sqrt / warning | 2 | clean_without_exact_images | 2189 | 0.8013 | 0.6812 | 0.3882 | 0.5410 | 0.4521 | — |

Per-condition results and provenance are in scores.csv. Equal-budget precision and recall are in review_budgets.csv.
