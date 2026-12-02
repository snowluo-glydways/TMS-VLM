# Constellation val subset (200 images, 2x upscaled): Qwen3.8-27B before / after LoRA

### 1. Classification (boxes matched class-agnostically, then labels compared)

| run | cls_matched@IoU0.5 | cls_acc@IoU0.5 | cls_recall_vehicle@IoU0.5 | cls_recall_pedestrian@IoU0.5 | cls_matched@IoU0.3 | cls_acc@IoU0.3 | other_label_preds |
|---|---|---|---|---|---|---|---|
| base_up2x | 899 | 0.9811 | 1.0 | 0.9194 | 1272 | 0.9788 | 0 |
| base_mtp_up2x | 895 | 0.981 | 1.0 | 0.9183 | 1267 | 0.9795 | 0 |
| base_jev_up2x | 900 | 0.9856 | 1.0 | 0.9384 | 1229 | 0.9845 | 0 |
| base_jev_up2x (score>=0.5) | 891 | 0.9899 | 1.0 | 0.9554 | 1215 | 0.9893 | 0 |
| lora_up2x | 1444 | 0.9993 | 1.0 | 0.9986 | 1476 | 0.998 | 0 |
| lora_mtp_up2x | 1448 | 0.9993 | 1.0 | 0.9986 | 1482 | 0.998 | 0 |
| lora_jev_up2x | 1383 | 0.9993 | 1.0 | 0.9985 | 1413 | 0.9979 | 0 |
| lora_jev_up2x (score>=0.5) | 1382 | 0.9993 | 1.0 | 0.9985 | 1412 | 0.9979 | 0 |
| lorajev_mtp_up2x | 1464 | 0.9986 | 1.0 | 0.9972 | 1492 | 0.9987 | 0 |
| lorajev_mtp_up2x (score>=0.5) | 1464 | 0.9986 | 1.0 | 0.9972 | 1492 | 0.9987 | 0 |
| lorajev_jev_up2x | 1457 | 0.9986 | 1.0 | 0.9972 | 1481 | 0.9986 | 0 |
| lorajev_jev_up2x (score>=0.5) | 1457 | 0.9986 | 1.0 | 0.9972 | 1481 | 0.9986 | 0 |

Confusion `base_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 688, pedestrian 0, other 0; GT pedestrian: vehicle 17, pedestrian 194, other 0

Confusion `base_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 708, pedestrian 0, other 0; GT pedestrian: vehicle 27, pedestrian 537, other 0

Confusion `base_mtp_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 687, pedestrian 0, other 0; GT pedestrian: vehicle 17, pedestrian 191, other 0

Confusion `base_mtp_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 707, pedestrian 0, other 0; GT pedestrian: vehicle 26, pedestrian 534, other 0

Confusion `base_jev_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 689, pedestrian 0, other 0; GT pedestrian: vehicle 13, pedestrian 198, other 0

Confusion `base_jev_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 709, pedestrian 0, other 0; GT pedestrian: vehicle 19, pedestrian 501, other 0

Confusion `base_jev_up2x (score>=0.5)` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 689, pedestrian 0, other 0; GT pedestrian: vehicle 9, pedestrian 193, other 0

Confusion `base_jev_up2x (score>=0.5)` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 709, pedestrian 0, other 0; GT pedestrian: vehicle 13, pedestrian 493, other 0

Confusion `lora_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 750, pedestrian 0, other 0; GT pedestrian: vehicle 1, pedestrian 693, other 0

Confusion `lora_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 755, pedestrian 0, other 0; GT pedestrian: vehicle 3, pedestrian 718, other 0

Confusion `lora_mtp_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 754, pedestrian 0, other 0; GT pedestrian: vehicle 1, pedestrian 693, other 0

Confusion `lora_mtp_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 759, pedestrian 0, other 0; GT pedestrian: vehicle 3, pedestrian 720, other 0

Confusion `lora_jev_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 736, pedestrian 0, other 0; GT pedestrian: vehicle 1, pedestrian 646, other 0

Confusion `lora_jev_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 743, pedestrian 1, other 0; GT pedestrian: vehicle 2, pedestrian 667, other 0

Confusion `lora_jev_up2x (score>=0.5)` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 736, pedestrian 0, other 0; GT pedestrian: vehicle 1, pedestrian 645, other 0

Confusion `lora_jev_up2x (score>=0.5)` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 743, pedestrian 1, other 0; GT pedestrian: vehicle 2, pedestrian 666, other 0

Confusion `lorajev_mtp_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 757, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 705, other 0

Confusion `lorajev_mtp_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 763, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 727, other 0

Confusion `lorajev_mtp_up2x (score>=0.5)` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 757, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 705, other 0

Confusion `lorajev_mtp_up2x (score>=0.5)` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 763, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 727, other 0

Confusion `lorajev_jev_up2x` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 751, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 704, other 0

Confusion `lorajev_jev_up2x` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 756, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 723, other 0

Confusion `lorajev_jev_up2x (score>=0.5)` @IoU0.5 (rows = GT, cols = predicted): GT vehicle: vehicle 751, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 704, other 0

Confusion `lorajev_jev_up2x (score>=0.5)` @IoU0.3 (rows = GT, cols = predicted): GT vehicle: vehicle 756, pedestrian 0, other 0; GT pedestrian: vehicle 2, pedestrian 723, other 0

### 2. Box metrics, mean over the 2 classes

| run | mF1@IoU0.5 | mAP@IoU0.5 | mAP50:95 | mF1@IoU0.3 | mAP@IoU0.3 |
|---|---|---|---|---|---|
| base_up2x | 0.5625 | 0.4416 | 0.198 | 0.7901 | 0.656 |
| base_mtp_up2x | 0.5616 | 0.442 | 0.1986 | 0.7906 | 0.6575 |
| base_jev_up2x | 0.5704 | 0.4633 | 0.2008 | 0.7768 | 0.694 |
| base_jev_up2x (score>=0.5) | 0.5743 | 0.4625 | 0.2006 | 0.7814 | 0.6906 |
| lora_up2x | 0.8649 | 0.7688 | 0.5135 | 0.882 | 0.7949 |
| lora_mtp_up2x | 0.8676 | 0.7733 | 0.5179 | 0.8859 | 0.8013 |
| lora_jev_up2x | 0.8572 | 0.7961 | 0.5419 | 0.8741 | 0.8158 |
| lora_jev_up2x (score>=0.5) | 0.8596 | 0.7956 | 0.5417 | 0.8767 | 0.8154 |
| lorajev_mtp_up2x | 0.8845 | 0.8028 | 0.535 | 0.9009 | 0.8312 |
| lorajev_mtp_up2x (score>=0.5) | 0.8845 | 0.8028 | 0.535 | 0.9009 | 0.8312 |
| lorajev_jev_up2x | 0.8812 | 0.8269 | 0.5654 | 0.8952 | 0.8477 |
| lorajev_jev_up2x (score>=0.5) | 0.8812 | 0.8269 | 0.5654 | 0.8952 | 0.8477 |

### 3a. vehicle

| run | vehicle_gt | vehicle_pred | vehicle_P@IoU0.5 | vehicle_R@IoU0.5 | vehicle_F1@IoU0.5 | vehicle_AP@IoU0.5 | vehicle_AP75 | vehicle_AP50:95 | vehicle_meanIoU_TP@IoU0.5 | vehicle_P@IoU0.3 | vehicle_R@IoU0.3 | vehicle_F1@IoU0.3 | vehicle_AP@IoU0.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_up2x | 797 | 763 | 0.9017 | 0.8632 | 0.8821 | 0.7953 | 0.305 | 0.3831 | 0.7562 | 0.9279 | 0.8883 | 0.9077 | 0.8383 |
| base_mtp_up2x | 797 | 760 | 0.9039 | 0.862 | 0.8825 | 0.7964 | 0.313 | 0.384 | 0.7563 | 0.9303 | 0.8871 | 0.9082 | 0.8397 |
| base_jev_up2x | 797 | 755 | 0.9126 | 0.8645 | 0.8879 | 0.8339 | 0.257 | 0.389 | 0.752 | 0.9391 | 0.8896 | 0.9137 | 0.8779 |
| base_jev_up2x (score>=0.5) | 797 | 736 | 0.9361 | 0.8645 | 0.8989 | 0.8339 | 0.257 | 0.389 | 0.752 | 0.9633 | 0.8896 | 0.925 | 0.8779 |
| lora_up2x | 797 | 770 | 0.974 | 0.941 | 0.9572 | 0.931 | 0.816 | 0.6967 | 0.8867 | 0.9805 | 0.9473 | 0.9636 | 0.9406 |
| lora_mtp_up2x | 797 | 773 | 0.9754 | 0.946 | 0.9605 | 0.9368 | 0.8207 | 0.7007 | 0.887 | 0.9819 | 0.9523 | 0.9669 | 0.9463 |
| lora_jev_up2x | 797 | 758 | 0.971 | 0.9235 | 0.9466 | 0.9179 | 0.8206 | 0.6968 | 0.88 | 0.9802 | 0.9322 | 0.9556 | 0.9298 |
| lora_jev_up2x (score>=0.5) | 797 | 757 | 0.9723 | 0.9235 | 0.9472 | 0.9179 | 0.8206 | 0.6968 | 0.88 | 0.9815 | 0.9322 | 0.9562 | 0.9298 |
| lorajev_mtp_up2x | 797 | 777 | 0.9743 | 0.9498 | 0.9619 | 0.9394 | 0.8244 | 0.7063 | 0.8882 | 0.982 | 0.9573 | 0.9695 | 0.9517 |
| lorajev_mtp_up2x (score>=0.5) | 797 | 777 | 0.9743 | 0.9498 | 0.9619 | 0.9394 | 0.8244 | 0.7063 | 0.8882 | 0.982 | 0.9573 | 0.9695 | 0.9517 |
| lorajev_jev_up2x | 797 | 768 | 0.9779 | 0.9423 | 0.9597 | 0.937 | 0.8474 | 0.7222 | 0.8886 | 0.9844 | 0.9486 | 0.9661 | 0.9455 |
| lorajev_jev_up2x (score>=0.5) | 797 | 768 | 0.9779 | 0.9423 | 0.9597 | 0.937 | 0.8474 | 0.7222 | 0.8886 | 0.9844 | 0.9486 | 0.9661 | 0.9455 |

### 3b. pedestrian

| run | pedestrian_gt | pedestrian_pred | pedestrian_P@IoU0.5 | pedestrian_R@IoU0.5 | pedestrian_F1@IoU0.5 | pedestrian_AP@IoU0.5 | pedestrian_AP75 | pedestrian_AP50:95 | pedestrian_meanIoU_TP@IoU0.5 | pedestrian_P@IoU0.3 | pedestrian_R@IoU0.3 | pedestrian_F1@IoU0.3 | pedestrian_AP@IoU0.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_up2x | 942 | 655 | 0.2962 | 0.2059 | 0.243 | 0.088 | 0.0001 | 0.0129 | 0.572 | 0.8198 | 0.5701 | 0.6725 | 0.4737 |
| base_mtp_up2x | 942 | 645 | 0.2961 | 0.2028 | 0.2407 | 0.0877 | 0.0001 | 0.0132 | 0.5737 | 0.8279 | 0.5669 | 0.673 | 0.4753 |
| base_jev_up2x | 942 | 624 | 0.3173 | 0.2102 | 0.2529 | 0.0928 | 0.0 | 0.0125 | 0.5717 | 0.8029 | 0.5318 | 0.6398 | 0.5101 |
| base_jev_up2x (score>=0.5) | 942 | 604 | 0.3195 | 0.2049 | 0.2497 | 0.0911 | 0.0 | 0.0122 | 0.5714 | 0.8162 | 0.5234 | 0.6378 | 0.5033 |
| lora_up2x | 942 | 852 | 0.8134 | 0.7357 | 0.7726 | 0.6065 | 0.3313 | 0.3303 | 0.8044 | 0.8427 | 0.7622 | 0.8004 | 0.6492 |
| lora_mtp_up2x | 942 | 847 | 0.8182 | 0.7357 | 0.7747 | 0.6099 | 0.3328 | 0.335 | 0.8057 | 0.8501 | 0.7643 | 0.8049 | 0.6563 |
| lora_jev_up2x | 942 | 741 | 0.8718 | 0.6858 | 0.7677 | 0.6743 | 0.4027 | 0.3871 | 0.8008 | 0.9001 | 0.7081 | 0.7926 | 0.7018 |
| lora_jev_up2x (score>=0.5) | 942 | 729 | 0.8848 | 0.6847 | 0.772 | 0.6734 | 0.402 | 0.3866 | 0.8008 | 0.9136 | 0.707 | 0.7971 | 0.7009 |
| lorajev_mtp_up2x | 942 | 805 | 0.8758 | 0.7484 | 0.8071 | 0.6662 | 0.3708 | 0.3637 | 0.8051 | 0.9031 | 0.7718 | 0.8323 | 0.7107 |
| lorajev_mtp_up2x (score>=0.5) | 942 | 805 | 0.8758 | 0.7484 | 0.8071 | 0.6662 | 0.3708 | 0.3637 | 0.8051 | 0.9031 | 0.7718 | 0.8323 | 0.7107 |
| lorajev_jev_up2x | 942 | 812 | 0.867 | 0.7473 | 0.8027 | 0.7167 | 0.4293 | 0.4085 | 0.8037 | 0.8904 | 0.7675 | 0.8244 | 0.7499 |
| lorajev_jev_up2x (score>=0.5) | 942 | 812 | 0.867 | 0.7473 | 0.8027 | 0.7167 | 0.4293 | 0.4085 | 0.8037 | 0.8904 | 0.7675 | 0.8244 | 0.7499 |

### 4. Latency (4x A100 TP=4, 1 image in flight; *_mtp / *_jev on the MTP server)

| run | latency_mean_s | latency_p90_s | output_tokens_mean | mtp_acceptance_rate | mtp_mean_acceptance_length | imgs_with_parse_fail |
|---|---|---|---|---|---|---|
| base_up2x | 3.612 | 5.682 | 252.2 |  |  | 0 |
| base_mtp_up2x | 1.818 | 2.711 | 249.9 | 0.8947 | 3.684 | 0 |
| base_jev_up2x | 1.512 | 2.259 | 131.3 | 0.7645 | 3.294 | 0 |
| base_jev_up2x (score>=0.5) | 1.512 | 2.259 | 131.3 | 0.7645 | 3.294 | 3 |
| lora_up2x | 3.762 | 5.733 | 266.1 |  |  | 0 |
| lora_mtp_up2x | 1.989 | 2.855 | 265.7 | 0.8215 | 3.465 | 0 |
| lora_jev_up2x | 1.607 | 2.289 | 145.2 | 0.6996 | 3.099 | 0 |
| lora_jev_up2x (score>=0.5) | 1.607 | 2.289 | 145.2 | 0.6996 | 3.099 | 3 |
| lorajev_mtp_up2x | 1.905 | 2.797 | 259.1 | 0.8286 | 3.486 | 0 |
| lorajev_mtp_up2x (score>=0.5) | 1.905 | 2.797 | 259.1 | 0.8286 | 3.486 | 0 |
| lorajev_jev_up2x | 1.712 | 2.477 | 153.1 | 0.6942 | 3.083 | 0 |
| lorajev_jev_up2x (score>=0.5) | 1.712 | 2.477 | 153.1 | 0.6942 | 3.083 | 0 |

