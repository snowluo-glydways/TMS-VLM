"""Build docs/small/: Qwen3-VL-2B vs Qwen3-VL-8B vs Qwen3.8-27B (all base / plain vLLM on 1 GPU).

Same 194 frames and the same 20 demo frames as the main page (docs/data.json).
There is no ground truth for this video, so "agreement" = box matching against the Qwen3.8-27B
output on the same frame (greedy IoU >= 0.5 after removing repeated boxes), not accuracy.

usage: .venv/bin/python scripts/make_small_demo.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tms_vlm.render import dedup, iou  # noqa: E402

RUNS = ["qwen3vl_2b", "qwen3vl_8b", "q27b_1gpu"]
REF = "q27b_1gpu"
OUT = ROOT / "docs/small"
MAX_TOKENS = 2048


def load(run):
    return {r["frame"]: r for r in map(json.loads, open(ROOT / f"results/{run}/detections.jsonl"))}


def match(pred, ref, thr=0.5):
    """Greedy one-to-one matching by IoU; returns number of matched pairs."""
    pairs = sorted(((iou(p, r), i, j) for i, p in enumerate(pred) for j, r in enumerate(ref)), reverse=True)
    up, ur, n = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in up and j not in ur:
            up.add(i); ur.add(j); n += 1
    return n


def main():
    d = {r: load(r) for r in RUNS}
    fr = sorted(set.intersection(*(set(x) for x in d.values())))
    demo_frames = [x["frame"] for x in json.load(open(ROOT / "docs/data.json"))["demo"]]
    clean = {r: {f: [b["box"] for b in dedup(d[r][f]["detections"])] for f in fr} for r in RUNS}

    summary = {}
    for r in RUNS:
        s = json.load(open(ROOT / f"results/{r}/summary.json"))
        lat = np.array([d[r][f]["latency"] for f in fr])
        raw_n = np.array([len(d[r][f]["detections"]) for f in fr])
        cln_n = np.array([len(clean[r][f]) for f in fr])
        tp = sum(match(clean[r][f], clean[REF][f]) for f in fr)
        npred, nref = cln_n.sum(), sum(len(clean[REF][f]) for f in fr)
        p, rc = tp / max(npred, 1), tp / max(nref, 1)
        ref_n = np.array([len(clean[REF][f]) for f in fr])
        s.update(frames=len(fr),
                 latency_mean_s=round(float(lat.mean()), 3), latency_p50_s=round(float(np.median(lat)), 3),
                 latency_p90_s=round(float(np.percentile(lat, 90)), 3),
                 latency_min_s=round(float(lat.min()), 3), latency_max_s=round(float(lat.max()), 3),
                 pedestrians_raw_mean=round(float(raw_n.mean()), 2),
                 pedestrians_mean=round(float(cln_n.mean()), 2),
                 dup_box_frac=round(float(1 - cln_n.sum() / max(raw_n.sum(), 1)), 3),
                 frames_truncated=int(sum(d[r][f]["completion_tokens"] >= MAX_TOKENS for f in fr)),
                 frames_repeating=int(sum(raw_n > cln_n)),
                 agree_precision=round(p, 3), agree_recall=round(rc, 3),
                 agree_f1=round(2 * p * rc / max(p + rc, 1e-9), 3),
                 count_mae=round(float(np.abs(cln_n - ref_n).mean()), 2),
                 count_exact_frac=round(float((cln_n == ref_n).mean()), 3))
        summary[r] = s
    # 27B on 4 GPUs (TP=4, main page) for reference
    summary["ref_27b_tp4"] = json.load(open(ROOT / "results/baseline/summary.json"))

    for r in RUNS:
        (OUT / "frames" / r).mkdir(parents=True, exist_ok=True)
        (OUT / "thumbs" / r).mkdir(parents=True, exist_ok=True)
        for f in demo_frames:
            name = f"frame_{f:06d}.jpg"
            src = ROOT / "results/vis" / r / name
            im = Image.open(src)
            im.save(OUT / "frames" / r / name, quality=85)
            im.resize((640, 360), Image.LANCZOS).save(OUT / "thumbs" / r / name, quality=82)

    def rec(r, f):
        x = d[r][f]
        return {"n": len(clean[r][f]), "n_raw": len(x["detections"]), "latency": x["latency"],
                "tokens": x["completion_tokens"],
                "match": match(clean[r][f], clean[REF][f]) if r != REF else len(clean[r][f])}

    data = {
        "runs": RUNS, "ref": REF, "summary": summary,
        "timeline": [{"frame": f, "t": d[REF][f]["t"], **{r: d[r][f]["latency"] for r in RUNS},
                      **{f"{r}_n": len(clean[r][f]) for r in RUNS},
                      **{f"{r}_tok": d[r][f]["completion_tokens"] for r in RUNS}} for f in fr],
        "demo": [{"frame": f, "t": d[REF][f]["t"], **{r: rec(r, f) for r in RUNS}} for f in demo_frames],
    }
    (OUT / "data.json").write_text(json.dumps(data))
    print(json.dumps({r: {k: summary[r][k] for k in ("latency_mean_s", "latency_p90_s", "completion_tokens_mean",
                                                     "decode_tok_per_s_mean", "pedestrians_raw_mean",
                                                     "pedestrians_mean", "frames_truncated", "agree_f1")}
                      for r in RUNS}, indent=1))


if __name__ == "__main__":
    main()
