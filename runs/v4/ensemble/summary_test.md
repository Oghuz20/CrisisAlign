# Seed ensemble and critical alert on test (experiment v4)

Ensemble: probabilities of seeds 42, 43, 44 averaged. Critical alert thresholds chosen on clean validation; test is scored once with them.

## Clean test: single seeds vs ensemble

              model                metric single seed (mean ± sd)  ensemble
    text+image pair           decision_f1                            0.6529
    text+image pair              ask_rate                            0.0957
    text+image pair         auto_accuracy                            0.7207
               text               text_f1         0.6695 ± 0.0049    0.6762
              image              image_f1         0.6959 ± 0.0078    0.6996
              image image_critical_recall         0.5380 ± 0.0318    0.5149
         multimodal               text_f1         0.6829 ± 0.0036    0.6865
         multimodal              image_f1         0.7079 ± 0.0072    0.7215
         multimodal image_critical_recall         0.5149 ± 0.0171    0.5347
         multimodal          labels_auroc         0.8264 ± 0.0010    0.8310
         multimodal           decision_f1         0.6546 ± 0.0038    0.6606
         multimodal              ask_rate         0.0915 ± 0.0017    0.0912
         multimodal         auto_accuracy         0.7286 ± 0.0061    0.7318
   multimodal_md0.3               text_f1         0.6821 ± 0.0044    0.6893
   multimodal_md0.3              image_f1         0.7099 ± 0.0009    0.7199
   multimodal_md0.3 image_critical_recall         0.5281 ± 0.0151    0.5347
   multimodal_md0.3          labels_auroc         0.8257 ± 0.0020    0.8311
   multimodal_md0.3           decision_f1         0.6570 ± 0.0062    0.6615
   multimodal_md0.3              ask_rate         0.0872 ± 0.0020    0.0841
   multimodal_md0.3         auto_accuracy         0.7342 ± 0.0029    0.7402
multimodal_swap0.25               text_f1         0.6769 ± 0.0010    0.6838
multimodal_swap0.25              image_f1         0.7033 ± 0.0082    0.7023
multimodal_swap0.25 image_critical_recall         0.4686 ± 0.0114    0.4752
multimodal_swap0.25          labels_auroc         0.8278 ± 0.0067    0.8338
multimodal_swap0.25           decision_f1         0.6512 ± 0.0068    0.6572
multimodal_swap0.25              ask_rate         0.0935 ± 0.0041    0.0930
multimodal_swap0.25         auto_accuracy         0.7229 ± 0.0050    0.7272

## Stress tests: post-level decision macro-F1 (with ask), ensemble

condition             clean  text_missing  image_missing
model                                                   
text+image pair      0.6529        0.4091         0.4321
multimodal           0.6606        0.4157         0.4447
multimodal_md0.3     0.6615        0.4069         0.4307
multimodal_swap0.25  0.6572        0.4209         0.4392

## Critical alert on clean test (affected individuals in caption or image)

argmax: alert when either head predicts the critical class (no threshold). 0.8 / 0.9: threshold reaching that recall on validation.

              model setting  threshold  recall  precision  alerts  alert_rate  positives
         multimodal  argmax        NaN   0.629      0.702     205       0.092        229
         multimodal     0.8     0.1716   0.799      0.527     347       0.155        229
         multimodal     0.9     0.0861   0.904      0.369     561       0.251        229
   multimodal_md0.3  argmax        NaN   0.620      0.686     207       0.093        229
   multimodal_md0.3     0.8     0.1815   0.782      0.538     333       0.149        229
   multimodal_md0.3     0.9     0.0946   0.882      0.379     533       0.238        229
multimodal_swap0.25  argmax        NaN   0.620      0.693     205       0.092        229
multimodal_swap0.25     0.8     0.1538   0.808      0.507     365       0.163        229
multimodal_swap0.25     0.9     0.0810   0.917      0.384     547       0.245        229
    text+image pair  argmax        NaN   0.629      0.655     220       0.098        229
    text+image pair     0.8     0.1770   0.812      0.488     381       0.170        229
    text+image pair     0.9     0.0946   0.930      0.353     603       0.270        229

## Critical alert recall with a missing input (same thresholds)

condition                    image_missing  text_missing
model               setting                             
multimodal          0.8              0.594         0.467
                    0.9              0.681         0.686
                    argmax           0.463         0.301
multimodal_md0.3    0.8              0.550         0.349
                    0.9              0.677         0.493
                    argmax           0.432         0.231
multimodal_swap0.25 0.8              0.607         0.472
                    0.9              0.699         0.664
                    argmax           0.454         0.288
text+image pair     0.8              0.559         0.410
                    0.9              0.677         0.502
                    argmax           0.441         0.249
