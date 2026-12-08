# Model card

The CrisisAlign v5 fused control is a research demonstration for humanitarian-category classification and review prioritization. It uses BERTweet-base and the CLIP ViT-B/16 vision encoder, each projected to 256 dimensions and concatenated. Two five-class heads and a learned agreement head receive the fused feature. The source configuration and receipt-derived hashes are in [the manifest](../src/crisisalign/manifest.json).

The selected run used CrisisMMD official train/dev preparation with 13,608 training pairs and 2,237 validation pairs. Selection used mean text/image macro-F1 on development data. The selected seed is 43 and selected epoch is 4. Approximate validation image F1 .7643, affected-individuals precision .598 and recall .632, label AP .8484 and image ECE .0250. Official test is a separate process. Validation includes 48 pairs with exact training image overlap. Model predictions can be wrong for conflicting, ambiguous, missing or unfamiliar inputs. In particular, the selected checkpoint missed 32 of 87 affected-individuals validation images. No operational emergency use is established.

## Third-party terms

The pinned [BERTweet repository](https://huggingface.co/vinai/bertweet-base/tree/b349c1243407b0dcffeabb2337497477286e27ab) declares MIT. Preserve the [VinAI license and copyright notice](https://github.com/VinAIResearch/BERTweet/blob/master/LICENSE) when redistributing its associated assets. OpenAI's [upstream CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE) is MIT. The [CLIP model card](https://github.com/openai/CLIP/blob/main/model-card.md#out-of-scope-use-cases) describes deployed use as out of scope. [CrisisMMD v2](https://huggingface.co/datasets/QCRI/CrisisMMD) declares CC BY-NC-SA 4.0. Keep dataset attribution and respect its terms. The upstream notices and dataset terms do not resolve the release owners' rights to redistribute this fine-tuned checkpoint. Confirm redistribution rights and include applicable notices before making weights public. No dataset samples or pretrained snapshots are included in the source tree.

## Official test evaluation (independent held-out)

The checkpoint (seed 43, epoch 4, BERTweet + CLIP ViT-B/16, fused routing, label-derived disagreement scoring) was selected using development data only. The official CrisisMMD v2 test split (2,237 pairs) was evaluated once, with no changes to weights, preprocessing, scoring or thresholds. "Development" below is the selection population; "Official test" is the independent held-out result.

| Metric | Development | Official test |
|---|---:|---:|
| Text macro-F1 | 0.7049 | 0.6821 |
| Image macro-F1 | 0.7643 | 0.7641 |
| Disagreement AP | 0.8484 | 0.8556 |
| Disagreement AUROC | 0.8417 | 0.8416 |
| Image ECE | 0.0250 | 0.0270 |
| Affected-individuals image F1 | 0.6145 | 0.6304 |
| Disagreement recall at 60% workload | 84.1% | 83.0% |

### Fixed-workload review prioritization

Posts are ranked by disagreement score and a fixed share of the split is sent to human review. The test split has 1,267 true text/image label disagreements out of 2,237 pairs. Random selection would find about 126, 253, 506 and 760 at the four budgets.

| Review budget | True disagreements found |
|---|---:|
| 10% | 205 |
| 20% | 402 |
| 40% | 766 |
| 60% | 1,052 |

### Critical-class limitations (affected_individuals, image)

Support 101; true positives 58; false negatives 43; false positives 25; recall 57.4%; F1 0.6304. About 4 in 10 affected-individuals images are missed. This is a research system and must not be used for autonomous emergency triage.

### Image overlap

61 official test pairs have exact training-image matches (46 unique image digests). Full test image macro-F1 is 0.7641; excluding overlapping pairs it is 0.7667 (AP 0.8528). The full test metrics are primary; the overlap-excluded numbers are a secondary sensitivity analysis. Near-duplicate overlap was not fully assessed.

Reports: [summary](results/official_test/official_test_summary.md), [per-class](results/official_test/official_test_per_class.csv), [review budget](results/official_test/official_test_review_budget.csv), [overlap](results/official_test/official_test_overlap.md), [development vs test](results/official_test/validation_vs_test.svg), [confusion matrix](results/official_test/confusion_matrix.svg), [manifest](results/official_test/official_test_manifest.json).
