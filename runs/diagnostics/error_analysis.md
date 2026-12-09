# Error and robustness analysis

Comparison CSV covers 342 model/seed/condition/subset records plus three-seed means and sample SD. Metric details contains per-class P/R/F1/support and raw confusion matrices for both heads. All metrics are validation-only. Published reconciliation checks 1,170 routing values and 60 confusion matrices. Counts, matrices, classification and alert metrics agree exactly. Ranking differences are bounded by 2.3e-16 and ECE differences by 1.2e-8 due to floating-point summation. Historical dropout image/critical F1, label AP and ECE round to .7590/.5965/.8491/.0223 as reported.

## Selected routing fused seed 43

Class order in the two matrices is affected individuals, infrastructure, not humanitarian, other relevant information, rescue. Rows are actual and columns are predicted.

| Head | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Image | Affected | .598 | .632 | .615 | 87 |
| Image | Infrastructure | .839 | .822 | .830 | 443 |
| Image | Not humanitarian | .876 | .859 | .868 | 1,088 |
| Image | Other relevant | .745 | .743 | .744 | 338 |
| Image | Rescue | .733 | .801 | .765 | 281 |
| Text | Affected | .632 | .755 | .688 | 143 |
| Text | Infrastructure | .611 | .593 | .602 | 172 |
| Text | Not humanitarian | .751 | .680 | .714 | 625 |
| Text | Other relevant | .720 | .712 | .716 | 844 |
| Text | Rescue | .769 | .845 | .805 | 453 |

```text
Image                    Text
55 13  10   1   8        108  5   8  12  10
16 364 29  11  23         10 102  4  51   5
11 26 935  71  45         14  5 425 137  44
 2 13  66 251   6         34 51 102 601  56
 8 18  27   3 225          5  4  27  34 383
```

The critical image head has 55 true positives and 37 false positives. The 32 misses chiefly go to infrastructure (13), not humanitarian (10) and rescue (8). Image category confusions between not humanitarian and other relevant account for 137 decisions; the corresponding text categories account for 239. Those are annotation-review targets. The matrices do not identify mislabeling or prove the cause of a given error.

Image macro-F1 is .8421 on agreeing pairs and .6832 on conflicting pairs. Label-derived disagreement AP/AUROC is .8484/.8417 versus learned .7988/.7901. At 60% workload the label-derived score finds 1,029 out of 1,223, versus 979 with the learned head. Strict .5 label-score decisions alert 58.78% with precision .771 and recall .829. Use the workload comparison for review planning.

| Validation input | Text F1 | Image F1 | Hybrid AP | Hybrid AUROC |
|---|---:|---:|---:|---:|
| Clean | .7049 | .7643 | .8484 | .8417 |
| Text missing | .3163 | .7448 | .7458 | .7325 |
| Image missing | .7053 | .4156 | .7440 | .7303 |
| Text swapped | .6640 | .7374 | .9412 | .7805 |
| Image swapped | .6744 | .7628 | .9576 | .8132 |

Swaps intentionally select donors with different modality labels, substantially increasing disagreement prevalence. Compare the arms within a condition. A swapped AP above clean AP does not establish better natural-disagreement detection. Historical ensemble swap targets differ by seed, so those conditions are omitted from the legacy probability ensembles. Their clean and missing-input ensembles have equal target arrays.

## Mechanism from the controlled routing comparison

Against fused, image-first improves conflict image F1 by .0167/.0325/.0360, but reduces agreeing image F1 in all three seeds, by an average of .0435. Overall image F1 changes by +.0007/+.0019/−.0115. When the image is available, image-first produces the same image F1 for clean, text-missing and caption-swapped inputs. That is consistent with removing the direct path. Retaining image information is valuable when labels differ, and caption context can help when labels agree. The experiment changes learned features during training and does not prove that task gradients conflict.

Pooled across three repeats of the 87 critical examples, image-first reduces true positives from 159 to 154 and false positives from 110 to 105. Critical misclassifications into not humanitarian rise 34→42, and into infrastructure 42→44. Learned AP falls .0077 and the label-derived AUROC safeguard is breached by about .0010. The .0015 average image ECE reduction stems from seed 44 and reverses in seeds 42 and 43. The aggregate acceptance failure stands.

CrisisAlign ranks disagreement between humanitarian labels. The scores do not identify factual contradiction or misinformation.
