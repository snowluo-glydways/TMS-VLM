# Qwen3.8-27B before / after LoRA fine-tuning: Constellation (V2X roadside), images upscaled 2x

**Setup.** LoRA (r=16, alpha=32, language model only; vision encoder frozen) trained on 3,200 images from the
Constellation train split for 1 epoch (200 steps, effective batch 16, 4x A100-80GB data parallel, ~60 min).
Evaluated on the same 200-image val subset as before (disjoint from train; 797 vehicles, 942 pedestrians).
Both models use the same prompt, the same 2x-upscaled images, and the same plain vLLM server (TP=4, 1 image in flight).
The LoRA weights are merged into the base weights, so serving cost is unchanged.

### Classification accuracy (boxes matched to GT ignoring class, then labels compared)

| Model | Matched boxes @IoU0.5 | Accuracy @IoU0.5 | Vehicle recall | Pedestrian recall | Accuracy @IoU0.3 |
|---|---|---|---|---|---|
| Base | 899 | 98.1% | 100% | 91.9% | 97.9% |
| LoRA | **1,444** | **99.9%** | 100% | **99.9%** | **99.8%** |

Confusion @IoU0.5 (rows = GT): Base: vehicle→vehicle 688, pedestrian→vehicle 17, pedestrian→pedestrian 194.
LoRA: vehicle→vehicle 750, pedestrian→vehicle 1, pedestrian→pedestrian 693.

### Bounding-box metrics

| Class | Model | Precision@0.5 | Recall@0.5 | F1@0.5 | AP50 | AP75 | AP50:95 | Mean IoU (TP) | F1@0.3 | AP@0.3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Vehicle | Base | 0.902 | 0.863 | 0.882 | 0.795 | 0.305 | 0.383 | 0.756 | 0.908 | 0.838 |
| Vehicle | LoRA | **0.974** | **0.941** | **0.957** | **0.931** | **0.816** | **0.697** | **0.887** | **0.964** | **0.941** |
| Pedestrian | Base | 0.296 | 0.206 | 0.243 | 0.088 | 0.000 | 0.013 | 0.572 | 0.673 | 0.474 |
| Pedestrian | LoRA | **0.813** | **0.736** | **0.773** | **0.607** | **0.331** | **0.330** | **0.804** | **0.800** | **0.649** |
| **Mean (2 classes)** | Base | | | 0.563 | 0.442 | | 0.198 | | 0.790 | 0.656 |
| **Mean (2 classes)** | LoRA | | | **0.865** | **0.769** | | **0.514** | | **0.882** | **0.795** |

Pedestrian box shape (median predicted / GT): Base width 0.51, height 0.95; LoRA width 0.98, height 0.99.

### Latency

| Model | Latency mean (s) | Latency p90 (s) | Output tokens |
|---|---|---|---|
| Base | 3.61 | 5.68 | 252 |
| LoRA | 3.76 | 5.73 | 266 |

Notes: AP uses a score of exp(mean token log-prob) for each box's generated text, with the same rule for both models.
Precision, recall, F1 and classification accuracy do not depend on this score.
