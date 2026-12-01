# Humanitarian-label disagreement on validation

Each row reports one seed. These development examples were also used for checkpoint selection.

Learned uses the agreement logit. Label-derived uses the complement of the class-probability dot product. Hybrid uses learned scores for unavailable inputs. Hard argmax is binary. AP and AUROC group tied scores. Threshold decisions use strict > 0.5. Review budgets use floor(fraction × rows) and break ties by lexical (tweet_id, image_id).

Classification macro-F1 includes all five classes. Classification ECE uses 15 equal-width bins of top-class confidence. Bin confidence–accuracy gaps are weighted by occupancy. Label-derived warnings are ranking scores.

## Clean warning scores

| Run and checkpoint | Score | AP | AUROC | Precision | Recall | F1 | Alerts | Alert rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | learned | 0.7876 | 0.7683 | 0.7031 | 0.7727 | 0.7363 | 1344 | 0.6008 |
| multimodal / classification / seed 42 | label_derived | 0.8299 | 0.8179 | 0.7093 | 0.8757 | 0.7838 | 1510 | 0.6750 |
| multimodal / classification / seed 42 | hybrid | 0.8299 | 0.8179 | 0.7093 | 0.8757 | 0.7838 | 1510 | 0.6750 |
| multimodal / classification / seed 42 | hard_argmax | 0.7135 | 0.7438 | 0.7546 | 0.8021 | 0.7776 | 1300 | 0.5811 |
| multimodal / warning / seed 42 | learned | 0.7991 | 0.7828 | 0.7034 | 0.8201 | 0.7573 | 1426 | 0.6375 |
| multimodal / warning / seed 42 | label_derived | 0.8455 | 0.8290 | 0.7036 | 0.8888 | 0.7854 | 1545 | 0.6907 |
| multimodal / warning / seed 42 | hybrid | 0.8455 | 0.8290 | 0.7036 | 0.8888 | 0.7854 | 1545 | 0.6907 |
| multimodal / warning / seed 42 | hard_argmax | 0.7098 | 0.7381 | 0.7555 | 0.7809 | 0.7680 | 1264 | 0.5650 |
| multimodal [capped-sqrt] / classification / seed 42 | learned | 0.7903 | 0.7695 | 0.7061 | 0.7719 | 0.7375 | 1337 | 0.5977 |
| multimodal [capped-sqrt] / classification / seed 42 | label_derived | 0.8312 | 0.8173 | 0.7075 | 0.8823 | 0.7853 | 1525 | 0.6817 |
| multimodal [capped-sqrt] / classification / seed 42 | hybrid | 0.8312 | 0.8173 | 0.7075 | 0.8823 | 0.7853 | 1525 | 0.6817 |
| multimodal [capped-sqrt] / classification / seed 42 | hard_argmax | 0.7122 | 0.7413 | 0.7567 | 0.7882 | 0.7721 | 1274 | 0.5695 |
| multimodal [capped-sqrt] / warning / seed 42 | learned | 0.8007 | 0.7837 | 0.7032 | 0.8193 | 0.7568 | 1425 | 0.6370 |
| multimodal [capped-sqrt] / warning / seed 42 | label_derived | 0.8412 | 0.8246 | 0.6980 | 0.8937 | 0.7838 | 1566 | 0.7000 |
| multimodal [capped-sqrt] / warning / seed 42 | hybrid | 0.8412 | 0.8246 | 0.6980 | 0.8937 | 0.7838 | 1566 | 0.7000 |
| multimodal [capped-sqrt] / warning / seed 42 | hard_argmax | 0.7093 | 0.7362 | 0.7591 | 0.7653 | 0.7622 | 1233 | 0.5512 |

## True disagreements found at equal workload

| Run and checkpoint | Score | 50% | 60% | 70% |
| --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | learned | 825 | 944 | 1051 |
| multimodal / classification / seed 42 | label_derived | 887 | 1006 | 1093 |
| multimodal / classification / seed 42 | hybrid | 887 | 1006 | 1093 |
| multimodal / classification / seed 42 | hard_argmax | 843 | 987 | 1030 |
| multimodal / warning / seed 42 | learned | 834 | 964 | 1060 |
| multimodal / warning / seed 42 | label_derived | 892 | 1009 | 1094 |
| multimodal / warning / seed 42 | hybrid | 892 | 1009 | 1094 |
| multimodal / warning / seed 42 | hard_argmax | 845 | 963 | 1028 |
| multimodal [capped-sqrt] / classification / seed 42 | learned | 829 | 945 | 1051 |
| multimodal [capped-sqrt] / classification / seed 42 | label_derived | 880 | 999 | 1091 |
| multimodal [capped-sqrt] / classification / seed 42 | hybrid | 880 | 999 | 1091 |
| multimodal [capped-sqrt] / classification / seed 42 | hard_argmax | 843 | 971 | 1027 |
| multimodal [capped-sqrt] / warning / seed 42 | learned | 834 | 962 | 1063 |
| multimodal [capped-sqrt] / warning / seed 42 | label_derived | 887 | 1006 | 1092 |
| multimodal [capped-sqrt] / warning / seed 42 | hybrid | 887 | 1006 | 1092 |
| multimodal [capped-sqrt] / warning / seed 42 | hard_argmax | 852 | 953 | 1017 |

## Classification and checkpoint trade-off

| Run and checkpoint | Epoch | Text macro-F1 | Image macro-F1 | Critical hits/support | Critical precision | Critical F1 | Image ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | 4 | 0.7008 | 0.6844 | 34/87 | 0.5667 | 0.4626 | 0.0200 |
| multimodal / warning / seed 42 | 2 | 0.6933 | 0.6590 | 25/87 | 0.5208 | 0.3704 | 0.0290 |
| multimodal [capped-sqrt] / classification / seed 42 | 4 | 0.6923 | 0.6909 | 43/87 | 0.4574 | 0.4751 | 0.0394 |
| multimodal [capped-sqrt] / warning / seed 42 | 2 | 0.6947 | 0.6853 | 35/87 | 0.5556 | 0.4667 | 0.0617 |

## Exact-image-overlap sensitivity

| Run and checkpoint | Score | Rows | Prevalence | AP | AUROC |
| --- | --- | --- | --- | --- | --- |
| multimodal / classification / seed 42 | learned | 2189 | 0.5455 | 0.7873 | 0.7699 |
| multimodal / classification / seed 42 | label_derived | 2189 | 0.5455 | 0.8294 | 0.8181 |
| multimodal / classification / seed 42 | hybrid | 2189 | 0.5455 | 0.8294 | 0.8181 |
| multimodal / classification / seed 42 | hard_argmax | 2189 | 0.5455 | 0.7133 | 0.7446 |
| multimodal / warning / seed 42 | learned | 2189 | 0.5455 | 0.7997 | 0.7849 |
| multimodal / warning / seed 42 | label_derived | 2189 | 0.5455 | 0.8444 | 0.8290 |
| multimodal / warning / seed 42 | hybrid | 2189 | 0.5455 | 0.8444 | 0.8290 |
| multimodal / warning / seed 42 | hard_argmax | 2189 | 0.5455 | 0.7090 | 0.7382 |
| multimodal [capped-sqrt] / classification / seed 42 | learned | 2189 | 0.5455 | 0.7903 | 0.7712 |
| multimodal [capped-sqrt] / classification / seed 42 | label_derived | 2189 | 0.5455 | 0.8305 | 0.8173 |
| multimodal [capped-sqrt] / classification / seed 42 | hybrid | 2189 | 0.5455 | 0.8305 | 0.8173 |
| multimodal [capped-sqrt] / classification / seed 42 | hard_argmax | 2189 | 0.5455 | 0.7117 | 0.7415 |
| multimodal [capped-sqrt] / warning / seed 42 | learned | 2189 | 0.5455 | 0.8013 | 0.7858 |
| multimodal [capped-sqrt] / warning / seed 42 | label_derived | 2189 | 0.5455 | 0.8394 | 0.8240 |
| multimodal [capped-sqrt] / warning / seed 42 | hybrid | 2189 | 0.5455 | 0.8394 | 0.8240 |
| multimodal [capped-sqrt] / warning / seed 42 | hard_argmax | 2189 | 0.5455 | 0.7085 | 0.7363 |

Per-condition results and provenance are in scores.csv. Equal-budget precision and recall are in review_budgets.csv.
