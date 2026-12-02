"""Merge a PEFT LoRA adapter into the original safetensors shards (W += alpha/r * B @ A).

Works on the original checkpoint files directly, so every tensor the HF model class does not load (the MTP head)
is kept and the result is served by vLLM exactly like the base model, without any LoRA runtime overhead.

  python merge.py ckpt/r16/final ../../models/Qwen3.8-27B-constellation-lora
"""
import json, shutil, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from common import MODEL


def main(adapter, out):
    adapter, out = Path(adapter), Path(out)
    cfg = json.load(open(adapter / "adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = {}
    with safe_open(adapter / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            lora[k] = f.get_tensor(k)
    deltas = {}
    for k in lora:
        if ".lora_A." not in k:
            continue
        base = k.split("base_model.model.", 1)[1].replace(".lora_A.weight", ".weight")
        deltas[base] = (lora[k], lora[k.replace(".lora_A.", ".lora_B.")])
    wmap = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    missing = [k for k in deltas if k not in wmap]
    assert not missing, f"adapter keys not in checkpoint: {missing[:5]}"
    out.mkdir(parents=True, exist_ok=True)
    for p in MODEL.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "crc32.txt":
            shutil.copy2(p, out / p.name)
    done = 0
    for shard in sorted(set(wmap.values())):
        tensors = {}
        with safe_open(MODEL / shard, "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                if k in deltas:
                    A, B = deltas[k]
                    t = (t.cuda().float() + scale * (B.cuda().float() @ A.cuda().float())).to(t.dtype).cpu()
                    done += 1
                tensors[k] = t
        save_file(tensors, out / shard, metadata=meta or {"format": "pt"})
        print(f"{shard}: {len(tensors)} tensors", flush=True)
    assert done == len(deltas), (done, len(deltas))
    (out / "MERGED_FROM.json").write_text(json.dumps({"base": str(MODEL), "adapter": str(adapter.resolve()),
                                                      "scale": scale, "merged_matrices": done}, indent=1))
    print(f"merged {done} LoRA matrices (scale {scale}) -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
