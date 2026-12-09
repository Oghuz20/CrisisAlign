# Humanitarian-label disagreement on validation

Each row reports one seed. These development examples were also used for checkpoint selection.

Learned uses the agreement logit. Label-derived uses the complement of the class-probability dot product. Hybrid uses learned scores for unavailable inputs. Hard argmax is binary. AP and AUROC group tied scores. Threshold decisions use strict > 0.5. Review budgets use floor(fraction × rows) and break ties by lexical (tweet_id, image_id).

Classification macro-F1 includes all five classes. Classification ECE uses 15 equal-width bins of top-class confidence. Bin confidence–accuracy gaps are weighted by occupancy. Label-derived warnings are ranking scores.

## Clean warning scores

| Run and checkpoint | Score | AP | AUROC | Precision | Recall | F1 | Alerts | Alert rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3 multimodal / classification / seed 42 | learned | 0.8034 | 0.7825 | 0.7096 | 0.8070 | 0.7552 | 1391 | 0.6218 |
| v3 multimodal / classification / seed 42 | label_derived | 0.8430 | 0.8292 | 0.7049 | 0.8986 | 0.7901 | 1559 | 0.6969 |
| v3 multimodal / classification / seed 42 | hybrid | 0.8430 | 0.8292 | 0.7049 | 0.8986 | 0.7901 | 1559 | 0.6969 |
| v3 multimodal / classification / seed 42 | hard_argmax | 0.7178 | 0.7467 | 0.7652 | 0.7833 | 0.7741 | 1252 | 0.5597 |
| v3 multimodal / warning / seed 42 | learned | 0.8034 | 0.7825 | 0.7096 | 0.8070 | 0.7552 | 1391 | 0.6218 |
| v3 multimodal / warning / seed 42 | label_derived | 0.8430 | 0.8292 | 0.7049 | 0.8986 | 0.7901 | 1559 | 0.6969 |
| v3 multimodal / warning / seed 42 | hybrid | 0.8430 | 0.8292 | 0.7049 | 0.8986 | 0.7901 | 1559 | 0.6969 |
| v3 multimodal / warning / seed 42 | hard_argmax | 0.7178 | 0.7467 | 0.7652 | 0.7833 | 0.7741 | 1252 | 0.5597 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | learned | 0.8011 | 0.7777 | 0.7006 | 0.7980 | 0.7462 | 1393 | 0.6227 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | label_derived | 0.8361 | 0.8247 | 0.7101 | 0.8814 | 0.7866 | 1518 | 0.6786 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | hybrid | 0.8361 | 0.8247 | 0.7101 | 0.8814 | 0.7866 | 1518 | 0.6786 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | hard_argmax | 0.7113 | 0.7396 | 0.7577 | 0.7800 | 0.7687 | 1259 | 0.5628 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | learned | 0.8043 | 0.7818 | 0.7013 | 0.8103 | 0.7519 | 1413 | 0.6316 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | label_derived | 0.8400 | 0.8282 | 0.7035 | 0.8962 | 0.7882 | 1558 | 0.6965 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | hybrid | 0.8400 | 0.8282 | 0.7035 | 0.8962 | 0.7882 | 1558 | 0.6965 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | hard_argmax | 0.7137 | 0.7407 | 0.7651 | 0.7645 | 0.7648 | 1222 | 0.5463 |
| v2 multimodal / classification / seed 42 | learned | 0.7876 | 0.7683 | 0.7031 | 0.7727 | 0.7363 | 1344 | 0.6008 |
| v2 multimodal / classification / seed 42 | label_derived | 0.8299 | 0.8179 | 0.7093 | 0.8757 | 0.7838 | 1510 | 0.6750 |
| v2 multimodal / classification / seed 42 | hybrid | 0.8299 | 0.8179 | 0.7093 | 0.8757 | 0.7838 | 1510 | 0.6750 |
| v2 multimodal / classification / seed 42 | hard_argmax | 0.7135 | 0.7438 | 0.7546 | 0.8021 | 0.7776 | 1300 | 0.5811 |

## True disagreements found at equal workload

| Run and checkpoint | Score | 50% | 60% | 70% |
| --- | --- | --- | --- | --- |
| v3 multimodal / classification / seed 42 | learned | 839 | 964 | 1059 |
| v3 multimodal / classification / seed 42 | label_derived | 893 | 1007 | 1100 |
| v3 multimodal / classification / seed 42 | hybrid | 893 | 1007 | 1100 |
| v3 multimodal / classification / seed 42 | hard_argmax | 856 | 967 | 1027 |
| v3 multimodal / warning / seed 42 | learned | 839 | 964 | 1059 |
| v3 multimodal / warning / seed 42 | label_derived | 893 | 1007 | 1100 |
| v3 multimodal / warning / seed 42 | hybrid | 893 | 1007 | 1100 |
| v3 multimodal / warning / seed 42 | hard_argmax | 856 | 967 | 1027 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | learned | 824 | 952 | 1053 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | label_derived | 882 | 1004 | 1097 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | hybrid | 882 | 1004 | 1097 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | hard_argmax | 850 | 965 | 1030 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | learned | 836 | 962 | 1057 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | label_derived | 891 | 1010 | 1100 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | hybrid | 891 | 1010 | 1100 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | hard_argmax | 855 | 956 | 1018 |
| v2 multimodal / classification / seed 42 | learned | 825 | 944 | 1051 |
| v2 multimodal / classification / seed 42 | label_derived | 887 | 1006 | 1093 |
| v2 multimodal / classification / seed 42 | hybrid | 887 | 1006 | 1093 |
| v2 multimodal / classification / seed 42 | hard_argmax | 843 | 987 | 1030 |

## Classification and checkpoint trade-off

| Run and checkpoint | Epoch | Text macro-F1 | Image macro-F1 | Critical hits/support | Critical precision | Critical F1 | Image ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3 multimodal / classification / seed 42 | 3 | 0.7020 | 0.6729 | 36/87 | 0.4737 | 0.4417 | 0.0330 |
| v3 multimodal / warning / seed 42 | 3 | 0.7020 | 0.6729 | 36/87 | 0.4737 | 0.4417 | 0.0330 |
| v3 multimodal [capped-sqrt] / classification / seed 42 | 5 | 0.7019 | 0.6898 | 40/87 | 0.4598 | 0.4598 | 0.0363 |
| v3 multimodal [capped-sqrt] / warning / seed 42 | 3 | 0.7014 | 0.6876 | 45/87 | 0.4500 | 0.4813 | 0.0621 |
| v2 multimodal / classification / seed 42 | 4 | 0.7008 | 0.6844 | 34/87 | 0.5667 | 0.4626 | 0.0200 |

Per-condition results and provenance are in scores.csv. Equal-budget precision and recall are in review_budgets.csv.
