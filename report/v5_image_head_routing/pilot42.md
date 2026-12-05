# V5 image-head routing validation

Decision: **continue**.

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

Full validation metrics, stress cases, confusion matrices and hashes: [pilot42.json](pilot42.json).
