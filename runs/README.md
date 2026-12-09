# Tracked research evidence

| Evidence | Files | Provenance |
|---|---|---|
| Historical standalone BERTweet and CLIP, plain fusion, dropout and caption-swap baselines | historical-main/v5 model histories and configs for seeds 42-44; historical-main/v2-v5 validation summaries | Original configs and histories, plus validation summaries with trailing whitespace normalized, from historical main b8ce4022eb99ff966e566d7216f595c6aa0a26de. Available logs and configuration do not establish exact encoder snapshots, dataset binding or released checkpoints for the historical models. |
| Matched routing control and image-first | routing/control_seed* and routing/treatment_seed*, routing/comparison.md | Original histories and validation manifests. Training public JSON files remove local paths and link to the originals by SHA-256. Producing code d69e9b2e28fed23f9e04a3427648798e85969f1d; reports published at 3d6880dc44ae9e7f759e84331b93e509a9d56fc7. |
| Earlier experimental v2/v3 | experimental-v2-v3/validation.md | Original aggregate report from 2bfe1c4a9f805535c25fb3ad1c8bd0e27f57e1a7. DistilBERT/MobileNet family, separate recipe and checkpoint objectives. |
| Development errors and overlap sensitivity | diagnostics | Aggregate audit reports. These describe comparisons of saved predictions with protocol labels. |
| Frozen official test | [Existing report directory](../docs/results/official_test/) | Unchanged aggregate report, metrics, per-class counts, workload, overlap sensitivity and run manifest. |

The six routing runs are matched within seed. Historical comparisons remain descriptive because original preparation/initialization evidence differs. Training source and dataset preparation are described in the [research guide](../research/README.md). Raw predictions, datasets, checkpoints, signed approvals and original private archive receipts are intentionally external.
