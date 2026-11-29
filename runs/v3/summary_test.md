# Results on test (experiment v3)

## Clean input: humanitarian labels (macro-F1 overall and on agree / conflict posts)

                                        all            agree         conflict  critical_recall              ECE
output model                                                                                                   
image  image                0.6874 ± 0.0047  0.6982 ± 0.0117  0.6407 ± 0.0042  0.4323 ± 0.0206  0.0204 ± 0.0055
       multimodal           0.6956 ± 0.0080  0.7587 ± 0.0182  0.6200 ± 0.0095  0.4257 ± 0.0262  0.0281 ± 0.0158
       multimodal_md0.3     0.7000 ± 0.0089  0.7774 ± 0.0044  0.6191 ± 0.0105  0.4455 ± 0.0454  0.0168 ± 0.0040
       multimodal_swap0.25  0.6882 ± 0.0109  0.7412 ± 0.0140  0.6195 ± 0.0171  0.4455 ± 0.0880  0.0353 ± 0.0126
text   multimodal           0.6813 ± 0.0090  0.7077 ± 0.0063  0.5949 ± 0.0132  0.6364 ± 0.0252  0.0546 ± 0.0134
       multimodal_md0.3     0.6856 ± 0.0043  0.7278 ± 0.0106  0.5876 ± 0.0096  0.6387 ± 0.0246  0.0488 ± 0.0031
       multimodal_swap0.25  0.6820 ± 0.0043  0.6989 ± 0.0170  0.6056 ± 0.0108  0.6294 ± 0.0121  0.0461 ± 0.0179
       text                 0.6700 ± 0.0067  0.6883 ± 0.0124  0.5955 ± 0.0029  0.6550 ± 0.0214  0.0451 ± 0.0242

## Clean input: conflict warning

                         conflict_F1  conflict_recall            AUROC
model                                                                 
always conflict      0.7230 ± 0.0000  1.0000 ± 0.0000  0.5000 ± 0.0000
text+image pair      0.7877 ± 0.0006  0.8473 ± 0.0032  0.8225 ± 0.0048
multimodal           0.7638 ± 0.0041  0.8044 ± 0.0066  0.7836 ± 0.0021
multimodal_md0.3     0.7612 ± 0.0106  0.7965 ± 0.0206  0.7824 ± 0.0058
multimodal_swap0.25  0.7798 ± 0.0037  0.8665 ± 0.0151  0.7852 ± 0.0030

## Stress tests: label macro-F1 by condition (mean over seeds)

condition                    clean  text_missing  image_missing  text_swapped  image_swapped
output model                                                                                
image  image                0.6874        0.6874         0.1282        0.6874         0.6768
       multimodal           0.6956        0.6785         0.3531        0.6571         0.6410
       multimodal_md0.3     0.7000        0.6825         0.3716        0.6448         0.6240
       multimodal_swap0.25  0.6882        0.6879         0.2601        0.6699         0.6568
text   multimodal           0.6813        0.2387         0.6681        0.6767         0.6633
       multimodal_md0.3     0.6856        0.2737         0.6748        0.6550         0.6486
       multimodal_swap0.25  0.6820        0.2436         0.6750        0.6767         0.6715
       text                 0.6700        0.0873         0.6700        0.6727         0.6700

## Stress tests: conflict-warning AUROC by condition

condition             clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                
multimodal           0.7836        0.7050         0.7069        0.6084         0.5756
multimodal_md0.3     0.7824        0.7142         0.7213        0.5945         0.5505
multimodal_swap0.25  0.7852        0.7069         0.7157        0.6245         0.5856
text+image pair      0.8225        0.6012         0.6358        0.8070         0.7870