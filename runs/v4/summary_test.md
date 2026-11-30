# Results on test (experiment v4)

## Clean input: humanitarian labels (macro-F1 overall and on agree / conflict posts)

                                        all            agree         conflict  critical_recall              ECE
output model                                                                                                   
image  image                0.6959 ± 0.0078  0.7113 ± 0.0138  0.6462 ± 0.0132  0.5380 ± 0.0318  0.0487 ± 0.0061
       multimodal           0.7079 ± 0.0072  0.7620 ± 0.0229  0.6373 ± 0.0081  0.5149 ± 0.0171  0.0445 ± 0.0052
       multimodal_md0.3     0.7099 ± 0.0009  0.7779 ± 0.0107  0.6286 ± 0.0046  0.5281 ± 0.0151  0.0349 ± 0.0026
       multimodal_swap0.25  0.7033 ± 0.0082  0.7419 ± 0.0085  0.6406 ± 0.0114  0.4686 ± 0.0114  0.0458 ± 0.0077
text   multimodal           0.6829 ± 0.0036  0.7068 ± 0.0078  0.5977 ± 0.0008  0.6480 ± 0.0146  0.0495 ± 0.0044
       multimodal_md0.3     0.6821 ± 0.0044  0.7252 ± 0.0082  0.5833 ± 0.0054  0.6457 ± 0.0107  0.0423 ± 0.0100
       multimodal_swap0.25  0.6769 ± 0.0010  0.7008 ± 0.0047  0.5955 ± 0.0043  0.6387 ± 0.0107  0.0569 ± 0.0121
       text                 0.6695 ± 0.0049  0.6858 ± 0.0110  0.5961 ± 0.0133  0.6457 ± 0.0398  0.0387 ± 0.0179

## Clean input: conflict warning

                                  conflict_F1  conflict_recall            AUROC               AP
model                                                                                           
always conflict               0.7230 ± 0.0000  1.0000 ± 0.0000  0.5000 ± 0.0000  0.5662 ± 0.0000
text+image pair               0.7845 ± 0.0046  0.8378 ± 0.0132  0.8230 ± 0.0020  0.8483 ± 0.0021
multimodal                    0.7607 ± 0.0042  0.8002 ± 0.0036  0.7784 ± 0.0017  0.8074 ± 0.0006
multimodal [labels]           0.8018 ± 0.0017  0.8894 ± 0.0048  0.8264 ± 0.0010  0.8521 ± 0.0017
multimodal [hybrid]           0.8018 ± 0.0017  0.8894 ± 0.0048  0.8264 ± 0.0010  0.8521 ± 0.0017
multimodal_md0.3              0.7565 ± 0.0064  0.7902 ± 0.0093  0.7764 ± 0.0018  0.8049 ± 0.0015
multimodal_md0.3 [labels]     0.8007 ± 0.0025  0.8652 ± 0.0023  0.8257 ± 0.0020  0.8508 ± 0.0034
multimodal_md0.3 [hybrid]     0.8007 ± 0.0025  0.8652 ± 0.0023  0.8257 ± 0.0020  0.8508 ± 0.0034
multimodal_swap0.25           0.7751 ± 0.0037  0.8468 ± 0.0202  0.7827 ± 0.0024  0.8103 ± 0.0021
multimodal_swap0.25 [labels]  0.7995 ± 0.0021  0.8963 ± 0.0055  0.8278 ± 0.0067  0.8570 ± 0.0078
multimodal_swap0.25 [hybrid]  0.7995 ± 0.0021  0.8963 ± 0.0055  0.8278 ± 0.0067  0.8570 ± 0.0078

## Stress tests: label macro-F1 by condition (mean over seeds)

condition                    clean  text_missing  image_missing  text_swapped  image_swapped
output model                                                                                
image  image                0.6959        0.6959         0.1282        0.6959         0.6979
       multimodal           0.7079        0.6835         0.3514        0.6657         0.6591
       multimodal_md0.3     0.7099        0.6918         0.4041        0.6483         0.6394
       multimodal_swap0.25  0.7033        0.6908         0.3228        0.6821         0.6790
text   multimodal           0.6829        0.2431         0.6729        0.6682         0.6645
       multimodal_md0.3     0.6821        0.2669         0.6730        0.6551         0.6540
       multimodal_swap0.25  0.6769        0.2215         0.6709        0.6808         0.6668
       text                 0.6695        0.0873         0.6695        0.6793         0.6695

## Stress tests: conflict-warning AUROC by condition

condition                      clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                         
text+image pair               0.8230        0.6052         0.6324        0.8023         0.7958
multimodal                    0.7784        0.7015         0.7032        0.6137         0.5707
multimodal [labels]           0.8264        0.6484         0.6973        0.7843         0.7609
multimodal [hybrid]           0.8264        0.7015         0.7032        0.7843         0.7609
multimodal_md0.3              0.7764        0.7085         0.7154        0.6063         0.5533
multimodal_md0.3 [labels]     0.8257        0.6908         0.7032        0.7669         0.7593
multimodal_md0.3 [hybrid]     0.8257        0.7085         0.7154        0.7669         0.7593
multimodal_swap0.25           0.7827        0.7046         0.7092        0.6245         0.5878
multimodal_swap0.25 [labels]  0.8278        0.6490         0.6991        0.7925         0.7793
multimodal_swap0.25 [hybrid]  0.8278        0.7046         0.7092        0.7925         0.7793

## Post-level decision, clean input (class or ask a person)

macro_f1_with_ask: 6 outcomes (5 classes + ask). auto_*: posts that the system and the annotation both settle automatically. coverage: share of settled posts decided without asking. ask_precision / ask_recall: asking on the posts whose two labels name different specific classes.

                    macro_f1_with_ask    auto_accuracy    auto_macro_f1         coverage         ask_rate    ask_precision       ask_recall  critical_recall
model                                                                                                                                                       
text+image pair       0.6486 ± 0.0019  0.7154 ± 0.0049  0.6967 ± 0.0064  0.9514 ± 0.0036  0.0975 ± 0.0049  0.5431 ± 0.0135  0.6396 ± 0.0250  0.4892 ± 0.0168
multimodal            0.6546 ± 0.0038  0.7286 ± 0.0061  0.7055 ± 0.0077  0.9558 ± 0.0023  0.0915 ± 0.0017  0.5572 ± 0.0155  0.6162 ± 0.0094  0.4516 ± 0.0161
multimodal_md0.3      0.6570 ± 0.0062  0.7342 ± 0.0029  0.7106 ± 0.0036  0.9586 ± 0.0043  0.0872 ± 0.0020  0.5646 ± 0.0344  0.5946 ± 0.0236  0.4435 ± 0.0081
multimodal_swap0.25   0.6512 ± 0.0068  0.7229 ± 0.0050  0.6987 ± 0.0053  0.9550 ± 0.0022  0.0935 ± 0.0041  0.5583 ± 0.0035  0.6306 ± 0.0255  0.4355 ± 0.0213

## Stress tests: post-level decision macro-F1 (with ask) by condition

condition             clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                
text+image pair      0.6486        0.4122         0.4290        0.6214         0.5798
multimodal           0.6546        0.4121         0.4408        0.6079         0.5610
multimodal_md0.3     0.6570        0.4025         0.4290        0.5985         0.5476
multimodal_swap0.25  0.6512        0.4167         0.4340        0.6238         0.5702