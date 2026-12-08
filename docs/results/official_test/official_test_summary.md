# Frozen official test and development comparison

| Population | N | Text F1 | Image F1 | Text ECE | Image ECE | Affected image F1 | AP | AUROC | 60% hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Development (selection population) | 2237 | 0.7049 | 0.7643 | 0.0539 | 0.0250 | 0.6145 | 0.8484 | 0.8417 | 1029 |
| full | 2237 | 0.6821 | 0.7641 | 0.0722 | 0.0270 | 0.6304 | 0.8556 | 0.8416 | 1052 |
| exclude_exact_train_overlap | 2176 | 0.6831 | 0.7667 | 0.0716 | 0.0267 | 0.6444 | 0.8528 | 0.8415 | 1019 |
