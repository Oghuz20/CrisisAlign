# Exact-overlap sensitivity

I reconstructed the exact-overlap mapping by joining hashed routing train/dev CSV image paths against the preflight image SHA-256 table. It reproduces all 48 dev IDs and 43 distinct image digests in the receipt. The 48 include 24 not-humanitarian, 13 infrastructure, six other relevant, three rescue and two affected-individuals image labels. There is zero train/dev tweet-ID intersection. Raw images are unavailable to independently rehash. Exact IDs and recorded hashes are supplied separately. The 555 historical removed training pairs came from a different approximate procedure against combined dev/test and include near matches. The counts are separate quantities.

The secondary set has 2,189 rows, 1,194 disagreements and 85 critical images. The 60% review limit moves from 1,342 to 1,313. Historical results below are positional and conditional on the supplied ordering. Routing results match verified IDs.

| Three-seed mean, clean | Text F1 full → filtered | Image F1 | Critical P/R/F1 | Label AP | Label AUROC | Image ECE | 60% hits |
|---|---|---|---|---|---|---|---|
| Historical dropout | .7066→.7075 | .7590→.7587 | .595/.598/.597→.598/.600/.599 | .84905→.84904 | .84437→.84483 | .02231→.02189 | 1031.0→1007.7 |
| Routing fused | .7069→.7073 | .7614→.7605 | .595/.609/.601→.595/.608/.601 | .84886→.84958 | .84379→.84454 | .03399→.03327 | 1030.7→1006.7 |
| Routing image-first | .7085→.7079 | .7584→.7587 | .596/.590/.592→.600/.592/.596 | .84822→.84902 | .83983→.84078 | .03252→.03175 | 1026.7→1003.3 |

Near-tied rankings are sensitive. Historical versus fused AP reverses by less than .0006. Fused retains slightly higher overall image and critical F1 than historical dropout. Filtered historical dropout finds one additional disagreement on average at the same 60% workload. Fused versus image-first conflict gains and agreeing losses persist. On filtered rows, the mean conflict gain is .0300 and the overall image loss is .0018. Excluding overlap from evaluation leaves this training exposure in place and cannot estimate the effect of overlap-free training. The main validation statistics and stress/threshold metrics are in the comparison CSV, with the two subset protocols explicit.

## Paired uncertainty, image-first minus fused

I used 1,000 percentile bootstrap replicates, resampling tweet groups and using the same draw for all arms and seeds. The statistic is the mean of the three fixed-seed differences. This estimates uncertainty over dev tweets conditional on the trained models. It does not estimate training-seed or event uncertainty.

| Metric | Full 95% interval | Exact-overlap-excluded interval |
|---|---|---|
| Overall image F1 | [−.0151, +.0100] | [−.0145, +.0100] |
| Conflict image F1 | [+.0134, +.0456] | [+.0125, +.0467] |
| Agree image F1 | [−.0715, −.0200] | [−.0695, −.0205] |
| Critical F1 | [−.0537, +.0354] | [−.0519, +.0421] |
| Label AP | [−.0081, +.0062] | [−.0078, +.0069] |
| Label AUROC | [−.0086, +.0008] | [−.0088, +.0012] |
| True disagreements at 60% | [−13, +4.0] | [−13.3, +4.0] |

The conflicts and agreements move in opposite directions with intervals separated from zero. The overall, rare-class and ranking estimates are less precise. Success still uses the frozen point-estimate requirements. Historical files lack IDs, so no ID-verified bootstrap is reported for historical-to-routing differences. Three seeds give sensitivity to initialization, with limited power for small differences.
