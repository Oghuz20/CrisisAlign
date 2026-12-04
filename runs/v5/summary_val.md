# Results on val (experiment v5)

## Clean input: humanitarian labels (macro-F1 overall and on agree / conflict posts)

                                        all            agree         conflict  critical_recall              ECE
output model                                                                                                   
image  image                0.7591 ± 0.0015  0.7891 ± 0.0030  0.7123 ± 0.0019  0.5709 ± 0.0239  0.0350 ± 0.0116
       multimodal           0.7564 ± 0.0030  0.8211 ± 0.0046  0.6899 ± 0.0085  0.5326 ± 0.0579  0.0501 ± 0.0183
       multimodal_md0.3     0.7590 ± 0.0028  0.8293 ± 0.0202  0.6817 ± 0.0065  0.5977 ± 0.0199  0.0223 ± 0.0043
       multimodal_swap0.25  0.7603 ± 0.0016  0.7963 ± 0.0066  0.7090 ± 0.0031  0.5517 ± 0.0460  0.0386 ± 0.0020
text   multimodal           0.7090 ± 0.0043  0.7333 ± 0.0179  0.6106 ± 0.0068  0.7226 ± 0.0246  0.0546 ± 0.0167
       multimodal_md0.3     0.7066 ± 0.0088  0.7577 ± 0.0097  0.5883 ± 0.0117  0.7786 ± 0.0265  0.0578 ± 0.0096
       multimodal_swap0.25  0.7078 ± 0.0008  0.7149 ± 0.0085  0.6193 ± 0.0051  0.7319 ± 0.0496  0.0574 ± 0.0208
       text                 0.7022 ± 0.0046  0.7025 ± 0.0105  0.6281 ± 0.0070  0.7483 ± 0.0252  0.0538 ± 0.0104

## Clean input: conflict warning

                                  conflict_F1  conflict_recall            AUROC               AP
model                                                                                           
always conflict               0.7069 ± 0.0000  1.0000 ± 0.0000  0.5000 ± 0.0000  0.5467 ± 0.0000
text+image pair               0.8000 ± 0.0050  0.8463 ± 0.0166  0.8445 ± 0.0058  0.8521 ± 0.0070
multimodal                    0.7664 ± 0.0067  0.8174 ± 0.0243  0.7919 ± 0.0084  0.8048 ± 0.0071
multimodal [labels]           0.8059 ± 0.0032  0.8814 ± 0.0067  0.8460 ± 0.0031  0.8530 ± 0.0048
multimodal [hybrid]           0.8059 ± 0.0032  0.8814 ± 0.0067  0.8460 ± 0.0031  0.8530 ± 0.0048
multimodal_md0.3              0.7535 ± 0.0138  0.7806 ± 0.0376  0.7916 ± 0.0037  0.8006 ± 0.0056
multimodal_md0.3 [labels]     0.8033 ± 0.0043  0.8376 ± 0.0090  0.8444 ± 0.0023  0.8491 ± 0.0025
multimodal_md0.3 [hybrid]     0.8033 ± 0.0043  0.8376 ± 0.0090  0.8444 ± 0.0023  0.8491 ± 0.0025
multimodal_swap0.25           0.7787 ± 0.0022  0.8858 ± 0.0082  0.7998 ± 0.0008  0.8130 ± 0.0036
multimodal_swap0.25 [labels]  0.8037 ± 0.0021  0.8891 ± 0.0107  0.8455 ± 0.0023  0.8546 ± 0.0052
multimodal_swap0.25 [hybrid]  0.8037 ± 0.0021  0.8891 ± 0.0107  0.8455 ± 0.0023  0.8546 ± 0.0052

## Stress tests: label macro-F1 by condition (mean over seeds)

condition                    clean  text_missing  image_missing  text_swapped  image_swapped
output model                                                                                
image  image                0.7591        0.7591         0.1309        0.7591         0.7819
       multimodal           0.7564        0.7513         0.3237        0.7429         0.7682
       multimodal_md0.3     0.7590        0.7572         0.3982        0.7272         0.7485
       multimodal_swap0.25  0.7603        0.7566         0.2061        0.7561         0.7783
text   multimodal           0.7090        0.2701         0.6933        0.7083         0.6935
       multimodal_md0.3     0.7066        0.3284         0.7084        0.6847         0.6833
       multimodal_swap0.25  0.7078        0.2415         0.6916        0.7073         0.6942
       text                 0.7022        0.0874         0.7022        0.7129         0.7022

## Stress tests: conflict-warning AUROC by condition

condition                      clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                         
text+image pair               0.8445        0.6001         0.6399        0.8386         0.8388
multimodal                    0.7919        0.7204         0.7053        0.5859         0.5562
multimodal [labels]           0.8460        0.6581         0.7067        0.8203         0.8152
multimodal [hybrid]           0.8460        0.7204         0.7053        0.8203         0.8152
multimodal_md0.3              0.7916        0.7266         0.7367        0.5631         0.5342
multimodal_md0.3 [labels]     0.8444        0.7245         0.7397        0.7938         0.8087
multimodal_md0.3 [hybrid]     0.8444        0.7266         0.7367        0.7938         0.8087
multimodal_swap0.25           0.7998        0.7220         0.7209        0.6013         0.5698
multimodal_swap0.25 [labels]  0.8455        0.6820         0.7092        0.8310         0.8301
multimodal_swap0.25 [hybrid]  0.8455        0.7220         0.7209        0.8310         0.8301

## Post-level decision, clean input (class or ask a person)

macro_f1_with_ask: 6 outcomes (5 classes + ask). auto_*: posts that the system and the annotation both settle automatically. coverage: share of settled posts decided without asking. ask_precision / ask_recall: asking on the posts whose two labels name different specific classes.

                    macro_f1_with_ask    auto_accuracy    auto_macro_f1         coverage         ask_rate    ask_precision       ask_recall  critical_recall
model                                                                                                                                                       
text+image pair       0.6948 ± 0.0040  0.7510 ± 0.0022  0.7375 ± 0.0026  0.9630 ± 0.0054  0.0869 ± 0.0070  0.6085 ± 0.0266  0.6743 ± 0.0302  0.5994 ± 0.0049
multimodal            0.6898 ± 0.0010  0.7535 ± 0.0050  0.7369 ± 0.0065  0.9672 ± 0.0059  0.0782 ± 0.0106  0.6148 ± 0.0215  0.6133 ± 0.0677  0.5714 ± 0.0291
multimodal_md0.3      0.6910 ± 0.0084  0.7542 ± 0.0064  0.7410 ± 0.0045  0.9630 ± 0.0071  0.0839 ± 0.0087  0.5953 ± 0.0400  0.6362 ± 0.0421  0.5882 ± 0.0146
multimodal_swap0.25   0.6964 ± 0.0020  0.7553 ± 0.0038  0.7406 ± 0.0029  0.9625 ± 0.0050  0.0867 ± 0.0061  0.6026 ± 0.0255  0.6667 ± 0.0201  0.5938 ± 0.0423

## Stress tests: post-level decision macro-F1 (with ask) by condition

condition             clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                
text+image pair      0.6948        0.4433         0.4618        0.6798         0.6387
multimodal           0.6898        0.4463         0.4673        0.6716         0.6316
multimodal_md0.3     0.6910        0.4417         0.4646        0.6505         0.6231
multimodal_swap0.25  0.6964        0.4484         0.4694        0.6761         0.6354