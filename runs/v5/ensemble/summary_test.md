# Seed ensemble and critical alert on test (experiment v5)

Ensemble: probabilities of seeds 42, 43, 44 averaged. Critical alert thresholds chosen on clean validation; test is scored once with them.

## Clean test: single seeds vs ensemble

              model                metric single seed (mean ± sd)  ensemble
    text+image pair           decision_f1                            0.6867
    text+image pair              ask_rate                            0.0979
    text+image pair         auto_accuracy                            0.7559
               text               text_f1         0.6789 ± 0.0025    0.6808
              image              image_f1         0.7626 ± 0.0067    0.7753
              image image_critical_recall         0.6040 ± 0.0262    0.6139
         multimodal               text_f1         0.6917 ± 0.0069    0.6960
         multimodal              image_f1         0.7587 ± 0.0092    0.7654
         multimodal image_critical_recall         0.5413 ± 0.0498    0.5446
         multimodal          labels_auroc         0.8413 ± 0.0021    0.8508
         multimodal           decision_f1         0.6881 ± 0.0047    0.6943
         multimodal              ask_rate         0.0894 ± 0.0074    0.0868
         multimodal         auto_accuracy         0.7588 ± 0.0028    0.7660
   multimodal_md0.3               text_f1         0.6877 ± 0.0041    0.6936
   multimodal_md0.3              image_f1         0.7570 ± 0.0040    0.7673
   multimodal_md0.3 image_critical_recall         0.5545 ± 0.0343    0.5743
   multimodal_md0.3          labels_auroc         0.8421 ± 0.0010    0.8490
   multimodal_md0.3           decision_f1         0.6884 ± 0.0018    0.6970
   multimodal_md0.3              ask_rate         0.0939 ± 0.0070    0.0890
   multimodal_md0.3         auto_accuracy         0.7590 ± 0.0021    0.7658
multimodal_swap0.25               text_f1         0.6851 ± 0.0012    0.6896
multimodal_swap0.25              image_f1         0.7556 ± 0.0051    0.7718
multimodal_swap0.25 image_critical_recall         0.5413 ± 0.0412    0.5644
multimodal_swap0.25          labels_auroc         0.8396 ± 0.0033    0.8468
multimodal_swap0.25           decision_f1         0.6840 ± 0.0020    0.7005
multimodal_swap0.25              ask_rate         0.0927 ± 0.0068    0.0939
multimodal_swap0.25         auto_accuracy         0.7541 ± 0.0037    0.7676

## Stress tests: post-level decision macro-F1 (with ask), ensemble

condition             clean  text_missing  image_missing
model                                                   
text+image pair      0.6867        0.4548         0.4475
multimodal           0.6943        0.4564         0.4617
multimodal_md0.3     0.6970        0.4545         0.4502
multimodal_swap0.25  0.7005        0.4597         0.4615

## Critical alert on clean test (affected individuals in caption or image)

argmax: alert when either head predicts the critical class (no threshold). 0.8 / 0.9: threshold reaching that recall on validation.

              model setting  threshold  recall  precision  alerts  alert_rate  positives
         multimodal  argmax        NaN   0.686      0.701     224       0.100        229
         multimodal     0.8     0.2283   0.799      0.620     295       0.132        229
         multimodal     0.9     0.0879   0.917      0.440     477       0.213        229
   multimodal_md0.3  argmax        NaN   0.707      0.669     242       0.108        229
   multimodal_md0.3     0.8     0.2497   0.795      0.591     308       0.138        229
   multimodal_md0.3     0.9     0.0960   0.926      0.447     474       0.212        229
multimodal_swap0.25  argmax        NaN   0.699      0.669     239       0.107        229
multimodal_swap0.25     0.8     0.2289   0.812      0.596     312       0.140        229
multimodal_swap0.25     0.9     0.0907   0.913      0.449     465       0.208        229
    text+image pair  argmax        NaN   0.725      0.675     246       0.110        229
    text+image pair     0.8     0.2503   0.799      0.602     304       0.136        229
    text+image pair     0.9     0.1024   0.878      0.452     445       0.199        229

## Critical alert recall with a missing input (same thresholds)

condition                    image_missing  text_missing
model               setting                             
multimodal          0.8              0.590         0.406
                    0.9              0.681         0.686
                    argmax           0.520         0.314
multimodal_md0.3    0.8              0.537         0.349
                    0.9              0.651         0.520
                    argmax           0.502         0.266
multimodal_swap0.25 0.8              0.590         0.415
                    0.9              0.668         0.585
                    argmax           0.515         0.314
text+image pair     0.8              0.533         0.354
                    0.9              0.616         0.459
                    argmax           0.493         0.301
