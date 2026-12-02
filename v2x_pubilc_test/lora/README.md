# LoRA fine-tuning of Qwen3.8-27B on Constellation (2-class detection, images upscaled 2x)

**Demo page: https://snowluo-glydways.github.io/TMS-VLM/lora/** (metrics, charts, side-by-side images)

Before / after LoRA fine-tuning for **vehicle + pedestrian** 2D detection on the public Constellation V2X roadside
dataset ([HF](https://huggingface.co/datasets/mehmetkeremturkcan/constellation_urban_intersection_dataset), CC BY-NC-SA 3.0),
plus the two inference speed-ups from the main pipeline (MTP, JEV-style + MTP), with and without JEV-specific training.

## Setup

- **Train**: Constellation `train` split (pre-transformation view), images upscaled 2x (832 -> 1664 px, bicubic, then
  JPEG q92, exactly what vLLM receives at test time).
- **Test**: the same 200-image `val` subset as the zero-shot V2X test (`../subset.json`; 797 vehicles, 942 pedestrians),
  disjoint from train. All runs use the same images and prompt per method.
- **LoRA**: r=16, alpha=32, dropout 0.05, on the language model only (full-attention q/k/v/o, linear-attention
  in_proj_qkv / in_proj_z / out_proj, MLP); vision encoder frozen. 108.8 M trainable params (0.40 %).
  AdamW lr 1e-4, 5 % warm-up + cosine, effective batch 16, 1 epoch. 4x A100-80GB data parallel (full bf16 model per GPU,
  gradient checkpointing, ~58 GB/GPU), ~18 s/step.
- Two adapters:
  - `ckpt/r16` (**LoRA**): 3,200 images, JSON-with-labels task only, 200 steps, ~60 min.
  - `ckpt/r16_jev` (**LoRA-JEV**): 4,000 images split 40 % JSON / 40 % box-only (`[[x1,y1,x2,y2],...]`) /
    20 % region check (one image, 8 questions: 5 GT regions -> their class, 3 background regions -> `none`),
    250 steps, ~75 min.
- **Serving**: the adapter is merged into the original safetensors shards (`merge.py`, keeps the MTP head) and served by
  vLLM (TP=4) like the base model, so there is no LoRA runtime overhead. One image in flight (true per-image latency).
- **Decoding**:
  - *Plain / MTP*: prompt asks for `{"bbox_2d": [...], "label": "vehicle"|"pedestrian"}`; MTP = built-in speculative
    decoding, 3 draft tokens (greedy, so same output as plain).
  - *JEV + MTP*: box-only output (answer prefilled with `[[`), then one parallel 1-token question per box
    "vehicle, pedestrian, or none?"; label = argmax(vehicle, pedestrian), score = its probability share.
- **Metrics**: classification accuracy = boxes matched to GT ignoring class (greedy, IoU >= 0.5), then labels compared.
  Box metrics per class (class-aware matching): P / R / F1 at IoU 0.5 and 0.3, VOC AP50, AP75, AP50:95, mean IoU of TPs.
  AP needs a score: exp(mean token log-prob) of each box's text for plain/MTP, the verify probability for JEV.

## Results (200 images)

| Weights | Decoding | Latency mean (s) | Speed-up | mF1@0.5 | mAP50 | mAP50:95 | Ped R@0.5 | Ped P@0.5 | Ped F1@0.5 | Veh F1@0.5 | Cls acc @IoU0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | Plain | 3.61 | 1.00x | 0.563 | 0.442 | 0.198 | 0.206 | 0.296 | 0.243 | 0.882 | 98.1 % |
| Base | MTP | 1.82 | 1.99x | 0.562 | 0.442 | 0.199 | 0.203 | 0.296 | 0.241 | 0.883 | 98.1 % |
| Base | JEV + MTP | 1.51 | 2.39x | 0.570 | 0.463 | 0.201 | 0.210 | 0.317 | 0.253 | 0.888 | 98.6 % |
| LoRA | Plain | 3.76 | 1.00x | 0.865 | 0.769 | 0.514 | 0.736 | 0.813 | 0.773 | 0.957 | 99.9 % |
| LoRA | MTP | 1.99 | 1.89x | 0.868 | 0.773 | 0.518 | 0.736 | 0.818 | 0.775 | 0.961 | 99.9 % |
| LoRA | JEV + MTP (not retrained) | **1.61** | **2.34x** | 0.857 | 0.796 | 0.542 | 0.686 | 0.872 | 0.768 | 0.947 | 99.9 % |
| LoRA-JEV | MTP (JSON) | 1.91 | 1.97x | **0.885** | 0.803 | 0.535 | **0.748** | **0.876** | **0.807** | **0.962** | 99.9 % |
| LoRA-JEV | JEV + MTP (retrained) | 1.71 | 2.20x | 0.881 | **0.827** | **0.565** | 0.747 | 0.867 | 0.803 | 0.960 | 99.9 % |

Speed-up is relative to plain decoding of the same weights (LoRA-JEV rows: relative to LoRA plain).
MTP acceptance rate: base 89.5 %, LoRA 82.2 %, LoRA-JEV 82.9 % (JSON); with JEV box-only output 70-76 %.
Full per-class tables, confusion matrices and IoU-0.3 metrics: `results/comparison.md`; English summary of the
first before/after comparison: `results/table_en.md`.

## Findings

1. **Classification was not the bottleneck.** When a box matches, the base model already labels it correctly 98.1 %
   of the time (errors: pedestrians called vehicles). After LoRA: 99.9 %. The big change is in how many objects are
   found and how well they are boxed (matched boxes @IoU0.5: 899 -> 1,444).
2. **Vehicles**: AP50 0.795 -> 0.931, AP75 0.305 -> 0.816, mean IoU 0.756 -> 0.887.
3. **Pedestrians: part of the IoU-0.5 gain is the annotation convention.** Constellation draws pedestrians as roughly
   square boxes ~2x wider than the person; the base model draws tight boxes (median predicted/GT width 0.51), LoRA learns
   the convention (0.98). With the convention-robust IoU 0.3, recall still improves 0.570 -> 0.762 and F1 0.673 -> 0.800,
   i.e. fewer missed small pedestrians. On a dataset with tight boxes, expect a smaller IoU-0.5 gain.
4. **MTP needs no retraining.** Greedy speculative decoding is lossless (accuracy within +/-0.005, numerical noise);
   LoRA lowers the acceptance rate 89.5 % -> 82.2 %, costing ~5 % of the speed-up. Not worth training the MTP head.
5. **JEV without retraining** is the fastest (2.34x) and ranks boxes best, but the LoRA never saw the box-only format and
   emits ~12 % fewer boxes (pedestrian recall 0.736 -> 0.686).
6. **JEV retrained (LoRA-JEV)** recovers recall (0.747) and gives the best AP of all runs (mAP50 0.827, mAP50:95 0.565)
   at 1.71 s (2.20x). The same adapter is also better in JSON mode (mF1@0.5 0.885), so one model serves both decodings.
   Limitation: the region check never answers `none` on the model's own boxes (all scores >= 0.5), so it ranks but does
   not filter. Training negatives were random background boxes; hard negatives (the model's own false positives) would
   be needed for filtering.
7. Remaining misses (LoRA): crowds on crosswalks, objects cut by the image border (70 of 224 missed pedestrians),
   small pedestrians in shadow (missed median width 29 px vs 33 px overall), and a few GT boxes with no visible person.

## Files

```
common.py         prompts (JSON, JEV boxes, JEV verify), GT loading, image pipeline, training targets
train.py          LoRA training (torchrun, 4 GPUs); --mix json:0.4,jev:0.4,verify:0.2 for the JEV version
merge.py          merge an adapter into the original safetensors shards (keeps the MTP head)
eval_cls.py       detect (--method plain|jev) / evaluate / vis
run_eval_all.sh   base vs LoRA, plain server
run_accel.sh      MTP and JEV+MTP for base and LoRA
run_jev.sh        LoRA-JEV: merge, MTP server, JSON+MTP and JEV+MTP
ckpt/<run>/train_log.jsonl, train_args.json    loss curve and config (adapter weights are not in git: 416 MB each)
results/<run>/predictions.jsonl, metrics.json, spec_decode.json;  results/comparison.md
logs/             training, serving, detection logs
```

Runs: `base_*` = original weights, `lora_*` = `ckpt/r16`, `lorajev_*` = `ckpt/r16_jev`; `_mtp` / `_jev` = decoding on
the MTP server. Annotated images (`vis/<run>/`, not in git) are produced by `python eval_cls.py vis --run <run>`.

## Reproduce

```bash
cd ~/TMS-VLM && . .venv/bin/activate && uv pip install peft accelerate flash-linear-attention
cd v2x_pubilc_test/data && unzip -q raw/constellation_pre_transformation.zip 'images/train/*' 'labels/train/*' -d constellation_pre
cd ../lora
torchrun --nproc_per_node 4 train.py --n-train 3200 --out ckpt/r16 && ./run_eval_all.sh && ./run_accel.sh
torchrun --nproc_per_node 4 train.py --n-train 4000 --mix json:0.4,jev:0.4,verify:0.2 --out ckpt/r16_jev && ./run_jev.sh
```

Each merged model takes ~52 GB of disk (`models/Qwen3.8-27B-constellation-lora[-jev]`).
