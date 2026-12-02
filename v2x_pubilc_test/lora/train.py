"""LoRA fine-tuning of Qwen3.8-27B for 2-class detection on the Constellation train split (images upscaled 2x).

4x A100-80GB, data parallel (full bf16 model on every GPU, ~54 GB) + gradient checkpointing, batch 1 per GPU.
LoRA on the language model only (full-attention q/k/v/o, linear-attention in_proj_qkv/in_proj_z/out_proj, MLP);
the vision tower is frozen. Loss only on the assistant answer tokens.

  torchrun --nproc_per_node 4 train.py --n-train 3200 --epochs 1 --out ckpt/r16
  torchrun --nproc_per_node 4 train.py --n-train 4000 --mix json:0.4,jev:0.4,verify:0.2 --out ckpt/r16_jev
"""
import argparse, json, math, os, random, time, zlib
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

from common import (DATA, MODEL, PROMPT, PROMPT_JEV_BOXES, PROMPT_JEV_VERIFY, load_gt, load_image_bgr,
                    jpeg_roundtrip_rgb, jev_target_text, target_text)

TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"


ANSWER_HEAD = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # what vLLM puts before the answer (thinking off)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def verify_turns(gts, rng, n_pos=5, n_neg=3):
    """JEV verification Q/A: GT boxes -> their class; background boxes (random, or a GT box shifted off its object,
    IoU < 0.1 with every GT) -> "none"."""
    qa = [(g["box"], g["label"]) for g in rng.sample(gts, min(n_pos, len(gts)))]
    sizes = [(g["box"][2] - g["box"][0], g["box"][3] - g["box"][1]) for g in gts] or [(45.0, 45.0)]
    tries = 0
    while sum(a == "none" for _, a in qa) < n_neg and tries < 200:
        tries += 1
        if gts and rng.random() < 0.5:  # shifted GT: hard negative of realistic size near objects
            g = rng.choice(gts)["box"]; w, h = g[2] - g[0], g[3] - g[1]
            dx, dy = rng.choice([-1, 1]) * w * rng.uniform(1.1, 2.5), rng.choice([-1, 1]) * h * rng.uniform(0.0, 2.0)
            b = [g[0] + dx, g[1] + dy, g[2] + dx, g[3] + dy]
        else:
            w, h = rng.choice(sizes); x, y = rng.uniform(0, 1000 - w), rng.uniform(0, 1000 - h)
            b = [x, y, x + w, y + h]
        b = [max(0.0, min(1000.0, v)) for v in b]
        if b[2] - b[0] < 5 or b[3] - b[1] < 5 or any(iou(b, g["box"]) >= 0.1 for g in gts):
            continue
        qa.append((b, "none"))
    rng.shuffle(qa)
    return qa


def build_sample(processor, name, task, rng):
    """task: "json" (PROMPT -> JSON with labels), "jev" (PROMPT_JEV_BOXES -> [[x1,y1,x2,y2],...]),
    "verify" (multi-turn: one image, several PROMPT_JEV_VERIFY questions, one-word answers)."""
    gts = load_gt("train", name)
    img = Image.fromarray(jpeg_roundtrip_rgb(load_image_bgr("train", name)))
    if task == "verify":
        msgs = []
        for i, (b, a) in enumerate(verify_turns(gts, rng)):
            q = PROMPT_JEV_VERIFY.format(x1=round(b[0]), y1=round(b[1]), x2=round(b[2]), y2=round(b[3]))
            content = ([{"type": "image"}] if i == 0 else []) + [{"type": "text", "text": q}]
            msgs += [{"role": "user", "content": content}, {"role": "assistant", "content": a}]
    else:
        prompt, ans = (PROMPT, target_text(gts)) if task == "json" else (PROMPT_JEV_BOXES, jev_target_text(gts))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": ans}]
    text = processor.apply_chat_template(msgs, tokenize=False, enable_thinking=False).rstrip("\n")
    x = processor(text=[text], images=[img], return_tensors="pt")
    # loss on every assistant answer: tokens after ANSWER_HEAD up to and including <|im_end|>
    ids = x["input_ids"][0].tolist()
    head = processor.tokenizer(ANSWER_HEAD, add_special_tokens=False)["input_ids"]
    end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    labels = torch.full_like(x["input_ids"], -100)
    i, n_ans = 0, 0
    while i <= len(ids) - len(head):
        if ids[i:i + len(head)] == head:
            j = i + len(head)
            while j < len(ids) and ids[j] != end_id:
                j += 1
            labels[0, i + len(head):j + 1] = x["input_ids"][0, i + len(head):j + 1]
            n_ans += 1; i = j
        i += 1
    assert n_ans == text.count(ANSWER_HEAD) and n_ans > 0, (n_ans, task)
    x["labels"] = labels
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)  # x 4 GPUs -> 16 images / step
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ckpt/r16")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N optimizer steps")
    ap.add_argument("--mix", default="json:1", help='task mix, e.g. "json:0.4,jev:0.4,verify:0.2" (fixed per image)')
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local); dev = torch.device("cuda", local)
    out = Path(__file__).resolve().parent / args.out
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": dev},
                                                        attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=TARGETS, bias="none"))
    if rank == 0:
        model.print_trainable_parameters()
    inner = model.base_model.model  # Qwen3_5ForConditionalGeneration with LoRA layers injected
    # (no DDP wrapper: we call the backbone directly and all-reduce the small LoRA grads ourselves)

    # data: fixed random subset of the train split (train and val splits are disjoint)
    names = sorted(p.name for p in (DATA / "images" / "train").glob("*.jpg"))
    random.Random(args.seed).shuffle(names)
    names = names[: args.n_train]
    mix = [(t, float(w)) for t, w in (p.split(":") for p in args.mix.split(","))]
    cum, task_of = 0.0, {}
    for k, n in enumerate(names):  # deterministic task assignment by position in the shuffled list
        f = (k + 0.5) / len(names); acc = 0.0
        for t, w in mix:
            acc += w / sum(w_ for _, w_ in mix)
            if f <= acc:
                task_of[n] = t; break
        else:
            task_of[n] = mix[-1][0]
    n_steps_total = math.ceil(len(names) * args.epochs / (world * args.grad_accum))
    if args.max_steps:
        n_steps_total = min(n_steps_total, args.max_steps)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    warm = max(1, int(0.05 * n_steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps_total))))

    log = open(out / "train_log.jsonl", "a") if rank == 0 else None
    if rank == 0:
        json.dump(vars(args) | {"n_images": len(names), "steps": n_steps_total, "world": world,
                                "task_counts": {t: sum(v == t for v in task_of.values()) for t, _ in mix}},
                  open(out / "train_args.json", "w"), indent=1)
    step, micro, t0 = 0, 0, time.time()
    acc_loss, acc_tok = torch.zeros((), device=dev), torch.zeros((), device=dev)
    epoch = 0
    model.train()
    while step < n_steps_total:
        order = names[:]; random.Random(args.seed + epoch).shuffle(order)
        for i in range(rank, len(order) - (len(order) % world), world):  # equal count per rank
            x = build_sample(processor, order[i], task_of[order[i]], random.Random(zlib.crc32(f"{order[i]}|{epoch}".encode())))
            x = {k: v.to(dev) for k, v in x.items()}
            labels = x.pop("labels")
            # hidden states only; lm_head is applied to the answer positions (saves the 2.7k x 248k logits)
            out_m = inner.model(**x, use_cache=False)
            hs = out_m.last_hidden_state[0, :-1]
            tgt = labels[0, 1:]
            sel = tgt != -100
            logits = inner.lm_head(hs[sel]).float()
            loss_sum = torch.nn.functional.cross_entropy(logits, tgt[sel], reduction="sum")
            ntok = sel.sum()
            # normalise by tokens (approximately: per-micro-batch mean, averaged over accumulation)
            loss = loss_sum / ntok / args.grad_accum
            sync = (micro + 1) % args.grad_accum == 0
            loss.backward()
            acc_loss += loss_sum.detach(); acc_tok += ntok
            micro += 1
            if not sync:
                continue
            # data parallel: average LoRA gradients over ranks
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            dist.all_reduce(acc_loss); dist.all_reduce(acc_tok)
            if rank == 0:
                rec = {"step": step, "loss": round((acc_loss / acc_tok).item(), 4), "lr": sched.get_last_lr()[0],
                       "grad_norm": round(gn.item(), 3), "elapsed_min": round((time.time() - t0) / 60, 2),
                       "mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            acc_loss.zero_(); acc_tok.zero_()
            if step % 50 == 0 and rank == 0:
                model.save_pretrained(out / f"step{step}")
            if step >= n_steps_total:
                break
        epoch += 1
    if rank == 0:
        model.save_pretrained(out / "final")
        print(f"saved -> {out / 'final'}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
