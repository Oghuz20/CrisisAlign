# Results on val (experiment v4)

## Clean input: humanitarian labels (macro-F1 overall and on agree / conflict posts)

                                        all            agree         conflict  critical_recall              ECE
output model                                                                                                   
image  image                0.6640 ± 0.0083  0.6472 ± 0.0024  0.6295 ± 0.0108  0.4138 ± 0.0754  0.0369 ± 0.0078
       multimodal           0.6923 ± 0.0095  0.7120 ± 0.0018  0.6315 ± 0.0131  0.4636 ± 0.0465  0.0411 ± 0.0118
       multimodal_md0.3     0.6752 ± 0.0089  0.7388 ± 0.0194  0.5887 ± 0.0093  0.4138 ± 0.0527  0.0216 ± 0.0037
       multimodal_swap0.25  0.6766 ± 0.0038  0.6846 ± 0.0320  0.6224 ± 0.0114  0.3908 ± 0.0115  0.0316 ± 0.0129
text   multimodal           0.7042 ± 0.0023  0.7244 ± 0.0087  0.6064 ± 0.0026  0.6503 ± 0.0121  0.0363 ± 0.0059
       multimodal_md0.3     0.7084 ± 0.0010  0.7486 ± 0.0116  0.6000 ± 0.0018  0.6807 ± 0.0202  0.0270 ± 0.0052
       multimodal_swap0.25  0.7023 ± 0.0018  0.7223 ± 0.0027  0.6097 ± 0.0093  0.6503 ± 0.0252  0.0379 ± 0.0081
       text                 0.7000 ± 0.0016  0.7213 ± 0.0113  0.6093 ± 0.0109  0.6807 ± 0.0265  0.0228 ± 0.0066

## Clean input: conflict warning

                                  conflict_F1  conflict_recall            AUROC               AP
model                                                                                           
always conflict               0.7069 ± 0.0000  1.0000 ± 0.0000  0.5000 ± 0.0000  0.5467 ± 0.0000
text+image pair               0.7781 ± 0.0017  0.8318 ± 0.0090  0.8191 ± 0.0035  0.8296 ± 0.0085
multimodal                    0.7466 ± 0.0035  0.7858 ± 0.0029  0.7766 ± 0.0004  0.7970 ± 0.0008
multimodal [labels]           0.7870 ± 0.0005  0.8744 ± 0.0024  0.8228 ± 0.0032  0.8310 ± 0.0047
multimodal [hybrid]           0.7870 ± 0.0005  0.8744 ± 0.0024  0.8228 ± 0.0032  0.8310 ± 0.0047
multimodal_md0.3              0.7449 ± 0.0076  0.7871 ± 0.0170  0.7753 ± 0.0015  0.7959 ± 0.0015
multimodal_md0.3 [labels]     0.7821 ± 0.0032  0.8476 ± 0.0116  0.8215 ± 0.0030  0.8326 ± 0.0038
multimodal_md0.3 [hybrid]     0.7821 ± 0.0032  0.8476 ± 0.0116  0.8215 ± 0.0030  0.8326 ± 0.0038
multimodal_swap0.25           0.7606 ± 0.0019  0.8438 ± 0.0214  0.7808 ± 0.0017  0.8005 ± 0.0021
multimodal_swap0.25 [labels]  0.7867 ± 0.0051  0.8872 ± 0.0057  0.8225 ± 0.0073  0.8332 ± 0.0101
multimodal_swap0.25 [hybrid]  0.7867 ± 0.0051  0.8872 ± 0.0057  0.8225 ± 0.0073  0.8332 ± 0.0101

## Stress tests: label macro-F1 by condition (mean over seeds)

condition                    clean  text_missing  image_missing  text_swapped  image_swapped
output model                                                                                
image  image                0.6640        0.6640         0.1309        0.6640         0.6804
       multimodal           0.6923        0.6513         0.3660        0.6272         0.6310
       multimodal_md0.3     0.6752        0.6431         0.4164        0.5958         0.6019
       multimodal_swap0.25  0.6766        0.6540         0.3328        0.6362         0.6466
text   multimodal           0.7042        0.2361         0.6989        0.6999         0.6888
       multimodal_md0.3     0.7084        0.2814         0.6997        0.6776         0.6763
       multimodal_swap0.25  0.7023        0.2159         0.6985        0.7019         0.6988
       text                 0.7000        0.0874         0.7000        0.7064         0.7000

## Stress tests: conflict-warning AUROC by condition

condition                      clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                         
text+image pair               0.8191        0.5942         0.6429        0.8032         0.7961
multimodal                    0.7766        0.6811         0.7107        0.6015         0.5335
multimodal [labels]           0.8228        0.6387         0.7126        0.7861         0.7591
multimodal [hybrid]           0.8228        0.6811         0.7107        0.7861         0.7591
multimodal_md0.3              0.7753        0.6937         0.7238        0.5851         0.5143
multimodal_md0.3 [labels]     0.8215        0.6833         0.7237        0.7580         0.7438
multimodal_md0.3 [hybrid]     0.8215        0.6937         0.7238        0.7580         0.7438
multimodal_swap0.25           0.7808        0.6884         0.7141        0.6133         0.5413
multimodal_swap0.25 [labels]  0.8225        0.6419         0.7104        0.8032         0.7774
multimodal_swap0.25 [hybrid]  0.8225        0.6884         0.7141        0.8032         0.7774

## Post-level decision, clean input (class or ask a person)

macro_f1_with_ask: 6 outcomes (5 classes + ask). auto_*: posts that the system and the annotation both settle automatically. coverage: share of settled posts decided without asking. ask_precision / ask_recall: asking on the posts whose two labels name different specific classes.

                    macro_f1_with_ask    auto_accuracy    auto_macro_f1         coverage         ask_rate    ask_precision       ask_recall  critical_recall
model                                                                                                                                                       
text+image pair       0.6469 ± 0.0010  0.7185 ± 0.0019  0.6977 ± 0.0008  0.9578 ± 0.0030  0.0846 ± 0.0046  0.5408 ± 0.0086  0.5848 ± 0.0231  0.5042 ± 0.0222
multimodal            0.6685 ± 0.0053  0.7342 ± 0.0032  0.7157 ± 0.0083  0.9644 ± 0.0022  0.0791 ± 0.0031  0.5859 ± 0.0091  0.5924 ± 0.0144  0.5266 ± 0.0350
multimodal_md0.3      0.6609 ± 0.0051  0.7283 ± 0.0031  0.7092 ± 0.0052  0.9675 ± 0.0030  0.0739 ± 0.0042  0.5953 ± 0.0158  0.5619 ± 0.0216  0.4902 ± 0.0097
multimodal_swap0.25   0.6609 ± 0.0035  0.7264 ± 0.0023  0.7087 ± 0.0013  0.9648 ± 0.0037  0.0776 ± 0.0041  0.5823 ± 0.0239  0.5771 ± 0.0151  0.5070 ± 0.0128

## Stress tests: post-level decision macro-F1 (with ask) by condition

condition             clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                
text+image pair      0.6469        0.3948         0.4549        0.6226         0.5838
multimodal           0.6685        0.4003         0.4586        0.6129         0.5527
multimodal_md0.3     0.6609        0.3834         0.4538        0.5892         0.5403
multimodal_swap0.25  0.6609        0.4040         0.4571        0.6095         0.5597