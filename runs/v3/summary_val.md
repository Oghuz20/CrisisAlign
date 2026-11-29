# Results on val (experiment v3)

## Clean input: humanitarian labels (macro-F1 overall and on agree / conflict posts)

                                        all            agree         conflict  critical_recall              ECE
output model                                                                                                   
image  image                0.6541 ± 0.0058  0.6377 ± 0.0157  0.6204 ± 0.0076  0.3142 ± 0.0176  0.0242 ± 0.0064
       multimodal           0.6738 ± 0.0018  0.7140 ± 0.0322  0.6028 ± 0.0228  0.3640 ± 0.0435  0.0223 ± 0.0099
       multimodal_md0.3     0.6754 ± 0.0025  0.7225 ± 0.0106  0.5984 ± 0.0036  0.3448 ± 0.0000  0.0223 ± 0.0026
       multimodal_swap0.25  0.6657 ± 0.0099  0.6861 ± 0.0197  0.6060 ± 0.0014  0.3525 ± 0.0847  0.0249 ± 0.0155
text   multimodal           0.7030 ± 0.0041  0.7141 ± 0.0090  0.6088 ± 0.0030  0.6573 ± 0.0121  0.0377 ± 0.0087
       multimodal_md0.3     0.7069 ± 0.0023  0.7483 ± 0.0055  0.5941 ± 0.0028  0.6597 ± 0.0146  0.0313 ± 0.0032
       multimodal_swap0.25  0.7019 ± 0.0049  0.7147 ± 0.0106  0.6126 ± 0.0028  0.6410 ± 0.0214  0.0340 ± 0.0116
       text                 0.7038 ± 0.0020  0.7260 ± 0.0054  0.6185 ± 0.0039  0.6830 ± 0.0081  0.0306 ± 0.0102

## Clean input: conflict warning

                         conflict_F1  conflict_recall            AUROC
model                                                                 
always conflict      0.7069 ± 0.0000  1.0000 ± 0.0000  0.5000 ± 0.0000
text+image pair      0.7815 ± 0.0040  0.8430 ± 0.0079  0.8215 ± 0.0038
multimodal           0.7507 ± 0.0039  0.8024 ± 0.0040  0.7768 ± 0.0054
multimodal_md0.3     0.7471 ± 0.0061  0.7953 ± 0.0152  0.7775 ± 0.0029
multimodal_swap0.25  0.7591 ± 0.0019  0.8575 ± 0.0119  0.7796 ± 0.0021

## Stress tests: label macro-F1 by condition (mean over seeds)

condition                    clean  text_missing  image_missing  text_swapped  image_swapped
output model                                                                                
image  image                0.6541        0.6541         0.1309        0.6541         0.6615
       multimodal           0.6738        0.6515         0.3629        0.6094         0.6199
       multimodal_md0.3     0.6754        0.6406         0.3730        0.5998         0.5953
       multimodal_swap0.25  0.6657        0.6562         0.2475        0.6202         0.6292
text   multimodal           0.7030        0.2298         0.6916        0.6981         0.6903
       multimodal_md0.3     0.7069        0.2807         0.7034        0.6805         0.6762
       multimodal_swap0.25  0.7019        0.2447         0.7008        0.7068         0.7002
       text                 0.7038        0.0874         0.7038        0.7189         0.7038

## Stress tests: conflict-warning AUROC by condition

condition             clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                
multimodal           0.7768        0.6834         0.7112        0.5968         0.5332
multimodal_md0.3     0.7775        0.6965         0.7271        0.5852         0.5154
multimodal_swap0.25  0.7796        0.6935         0.7172        0.6123         0.5434
text+image pair      0.8215        0.5886         0.6405        0.8116         0.7918