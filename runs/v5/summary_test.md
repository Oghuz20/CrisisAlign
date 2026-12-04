# Results on test (experiment v5)

## Clean input: humanitarian labels (macro-F1 overall and on agree / conflict posts)

                                        all            agree         conflict  critical_recall              ECE
output model                                                                                                   
image  image                0.7626 ± 0.0067  0.7743 ± 0.0214  0.7139 ± 0.0079  0.6040 ± 0.0262  0.0392 ± 0.0110
       multimodal           0.7587 ± 0.0092  0.7862 ± 0.0062  0.6978 ± 0.0192  0.5413 ± 0.0498  0.0517 ± 0.0148
       multimodal_md0.3     0.7570 ± 0.0040  0.8304 ± 0.0093  0.6763 ± 0.0072  0.5545 ± 0.0343  0.0267 ± 0.0064
       multimodal_swap0.25  0.7556 ± 0.0051  0.7812 ± 0.0065  0.6989 ± 0.0028  0.5413 ± 0.0412  0.0357 ± 0.0059
text   multimodal           0.6917 ± 0.0069  0.7061 ± 0.0055  0.6094 ± 0.0143  0.6993 ± 0.0140  0.0746 ± 0.0119
       multimodal_md0.3     0.6877 ± 0.0041  0.7327 ± 0.0020  0.5790 ± 0.0099  0.7506 ± 0.0107  0.0778 ± 0.0142
       multimodal_swap0.25  0.6851 ± 0.0012  0.7011 ± 0.0157  0.6062 ± 0.0047  0.7086 ± 0.0741  0.0779 ± 0.0211
       text                 0.6789 ± 0.0025  0.6787 ± 0.0170  0.6108 ± 0.0089  0.7179 ± 0.0398  0.0767 ± 0.0162

## Clean input: conflict warning

                                  conflict_F1  conflict_recall            AUROC               AP
model                                                                                           
always conflict               0.7230 ± 0.0000  1.0000 ± 0.0000  0.5000 ± 0.0000  0.5662 ± 0.0000
text+image pair               0.7962 ± 0.0024  0.8389 ± 0.0090  0.8390 ± 0.0034  0.8558 ± 0.0053
multimodal                    0.7714 ± 0.0098  0.8167 ± 0.0328  0.7874 ± 0.0033  0.8115 ± 0.0054
multimodal [labels]           0.8103 ± 0.0023  0.8776 ± 0.0065  0.8413 ± 0.0021  0.8612 ± 0.0033
multimodal [hybrid]           0.8103 ± 0.0023  0.8776 ± 0.0065  0.8413 ± 0.0021  0.8612 ± 0.0033
multimodal_md0.3              0.7575 ± 0.0138  0.7791 ± 0.0391  0.7860 ± 0.0074  0.8061 ± 0.0083
multimodal_md0.3 [labels]     0.8030 ± 0.0029  0.8331 ± 0.0113  0.8421 ± 0.0010  0.8616 ± 0.0029
multimodal_md0.3 [hybrid]     0.8030 ± 0.0029  0.8331 ± 0.0113  0.8421 ± 0.0010  0.8616 ± 0.0029
multimodal_swap0.25           0.7872 ± 0.0008  0.8860 ± 0.0096  0.8022 ± 0.0013  0.8239 ± 0.0054
multimodal_swap0.25 [labels]  0.8086 ± 0.0068  0.8868 ± 0.0059  0.8396 ± 0.0033  0.8590 ± 0.0038
multimodal_swap0.25 [hybrid]  0.8086 ± 0.0068  0.8868 ± 0.0059  0.8396 ± 0.0033  0.8590 ± 0.0038

## Stress tests: label macro-F1 by condition (mean over seeds)

condition                    clean  text_missing  image_missing  text_swapped  image_swapped
output model                                                                                
image  image                0.7626        0.7626         0.1282        0.7626         0.7622
       multimodal           0.7587        0.7577         0.3152        0.7482         0.7459
       multimodal_md0.3     0.7570        0.7485         0.3924        0.7309         0.7331
       multimodal_swap0.25  0.7556        0.7603         0.2044        0.7521         0.7580
text   multimodal           0.6917        0.2647         0.6753        0.6909         0.6770
       multimodal_md0.3     0.6877        0.3200         0.6828        0.6603         0.6626
       multimodal_swap0.25  0.6851        0.2364         0.6776        0.6917         0.6755
       text                 0.6789        0.0873         0.6789        0.6890         0.6789

## Stress tests: conflict-warning AUROC by condition

condition                      clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                         
text+image pair               0.8390        0.6140         0.6277        0.8266         0.8211
multimodal                    0.7874        0.7197         0.6986        0.6009         0.5920
multimodal [labels]           0.8413        0.6584         0.7001        0.8131         0.8057
multimodal [hybrid]           0.8413        0.7197         0.6986        0.8131         0.8057
multimodal_md0.3              0.7860        0.7230         0.7313        0.5821         0.5609
multimodal_md0.3 [labels]     0.8421        0.7239         0.7305        0.7819         0.7909
multimodal_md0.3 [hybrid]     0.8421        0.7230         0.7313        0.7819         0.7909
multimodal_swap0.25           0.8022        0.7260         0.7187        0.6175         0.6035
multimodal_swap0.25 [labels]  0.8396        0.6883         0.7080        0.8230         0.8171
multimodal_swap0.25 [hybrid]  0.8396        0.7260         0.7187        0.8230         0.8171

## Post-level decision, clean input (class or ask a person)

macro_f1_with_ask: 6 outcomes (5 classes + ask). auto_*: posts that the system and the annotation both settle automatically. coverage: share of settled posts decided without asking. ask_precision / ask_recall: asking on the posts whose two labels name different specific classes.

                    macro_f1_with_ask    auto_accuracy    auto_macro_f1         coverage         ask_rate    ask_precision       ask_recall  critical_recall
model                                                                                                                                                       
text+image pair       0.6845 ± 0.0031  0.7524 ± 0.0045  0.7385 ± 0.0024  0.9548 ± 0.0058  0.0953 ± 0.0075  0.5660 ± 0.0217  0.6505 ± 0.0272  0.5780 ± 0.0186
multimodal            0.6881 ± 0.0047  0.7588 ± 0.0028  0.7404 ± 0.0046  0.9594 ± 0.0049  0.0894 ± 0.0074  0.5841 ± 0.0194  0.6306 ± 0.0398  0.5376 ± 0.0283
multimodal_md0.3      0.6884 ± 0.0018  0.7590 ± 0.0021  0.7458 ± 0.0013  0.9548 ± 0.0040  0.0939 ± 0.0070  0.5590 ± 0.0062  0.6342 ± 0.0406  0.5699 ± 0.0123
multimodal_swap0.25   0.6840 ± 0.0020  0.7541 ± 0.0037  0.7367 ± 0.0030  0.9564 ± 0.0053  0.0927 ± 0.0068  0.5702 ± 0.0215  0.6378 ± 0.0236  0.5565 ± 0.0403

## Stress tests: post-level decision macro-F1 (with ask) by condition

condition             clean  text_missing  image_missing  text_swapped  image_swapped
model                                                                                
text+image pair      0.6845        0.4483         0.4484        0.6621         0.6216
multimodal           0.6881        0.4500         0.4590        0.6602         0.6162
multimodal_md0.3     0.6884        0.4426         0.4500        0.6343         0.6118
multimodal_swap0.25  0.6840        0.4560         0.4572        0.6674         0.6213