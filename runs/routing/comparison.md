# V5 image-head routing validation

Decision: **does not meet success criteria**.

| Seed | Endpoint | Control | Treatment | Difference |
| --- | --- | ---: | ---: | ---: |
| 42 | image_conflict_f1 | 0.6821 | 0.6988 | +0.0167 |
| 42 | image_f1 | 0.7527 | 0.7534 | +0.0007 |
| 42 | text_f1 | 0.7106 | 0.7174 | +0.0068 |
| 42 | image_ece | 0.0197 | 0.0275 | +0.0078 |
| 42 | critical_f1 | 0.5652 | 0.5876 | +0.0224 |
| 42 | critical_precision | 0.5361 | 0.5778 | +0.0417 |
| 42 | critical_hits | 52.0000 | 52.0000 | +0.0000 |
| 42 | label_ap | 0.8449 | 0.8491 | +0.0041 |
| 42 | label_auroc | 0.8424 | 0.8409 | -0.0015 |
| 42 | budget60_hits | 1030.0000 | 1031.0000 | +1.0000 |
| 43 | image_conflict_f1 | 0.6832 | 0.7157 | +0.0325 |
| 43 | image_f1 | 0.7643 | 0.7662 | +0.0019 |
| 43 | text_f1 | 0.7049 | 0.7019 | -0.0031 |
| 43 | image_ece | 0.0250 | 0.0357 | +0.0108 |
| 43 | critical_f1 | 0.6145 | 0.5989 | -0.0157 |
| 43 | critical_precision | 0.5978 | 0.5889 | -0.0089 |
| 43 | critical_hits | 55.0000 | 53.0000 | -2.0000 |
| 43 | label_ap | 0.8484 | 0.8532 | +0.0048 |
| 43 | label_auroc | 0.8417 | 0.8448 | +0.0030 |
| 43 | budget60_hits | 1029.0000 | 1026.0000 | -3.0000 |
| 44 | image_conflict_f1 | 0.6779 | 0.7140 | +0.0360 |
| 44 | image_f1 | 0.7672 | 0.7558 | -0.0115 |
| 44 | text_f1 | 0.7051 | 0.7061 | +0.0010 |
| 44 | image_ece | 0.0573 | 0.0343 | -0.0230 |
| 44 | critical_f1 | 0.6228 | 0.5904 | -0.0324 |
| 44 | critical_precision | 0.6500 | 0.6203 | -0.0297 |
| 44 | critical_hits | 52.0000 | 49.0000 | -3.0000 |
| 44 | label_ap | 0.8533 | 0.8425 | -0.0108 |
| 44 | label_auroc | 0.8472 | 0.8338 | -0.0134 |
| 44 | budget60_hits | 1033.0000 | 1023.0000 | -10.0000 |

Full validation metrics, stress cases, confusion matrices and hashes: [seeds42-44.json](seeds42-44.json).
