"""Before / after LoRA: 2-class (vehicle / pedestrian) detection on the Constellation val subset (../subset.json,
200 images), images upscaled 2x. Same prompt (common.PROMPT), same vLLM server settings for both models.

  python eval_cls.py detect --run base_up2x      # server: ../../scripts/serve.sh baseline   (base weights)
  python eval_cls.py detect --run lora_up2x      # server: MODEL=<merged> ../../scripts/serve.sh baseline
  python eval_cls.py evaluate                    # -> results/comparison.md, results/<run>/metrics.json
  python eval_cls.py vis --run lora_up2x

Box score (needed for AP only): exp(mean token logprob) over the generated text from the end of the previous
object to the end of this object (= existence decision + coordinates + label). Same rule for both models.
"""
import argparse, asyncio, json, math, re, sys, time
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, PROMPT, PROMPT_JEV_BOXES, PROMPT_JEV_VERIFY, UPSCALE, load_gt, load_image_bgr



HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tms_vlm.detect import NO_THINK, clean_box, encode_frame, image_msg, parse_json_array  # noqa: E402

RES = HERE / "results"
SUBSET = json.load(open(HERE.parent / "subset.json"))["images"]
SYN = {"pedestrian": ["pedestrian", "person", "people", "man", "woman", "child", "walker", "human"],
       "vehicle": ["vehicle", "car", "truck", "bus", "van", "suv", "taxi", "motorcycle", "motorbike", "bicycle",
                   "bike", "scooter", "trailer", "pickup"]}


def norm_label(s):
    s = str(s).lower().strip()
    for c, words in SYN.items():
        if any(w in s for w in words):
            return c
    return "other"


def parse_with_scores(text, toks):
    """toks: list of (token_str, logprob) whose concatenation is `text` (else scores = 1)."""
    ok = toks is not None and "".join(t for t, _ in toks) == text
    starts = np.cumsum([0] + [len(t) for t, _ in toks])[:-1] if ok else None
    dets, prev_end = [], 0
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            o = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        box = clean_box(o.get("bbox_2d", o.get("bbox", []))) if isinstance(o, dict) else None
        if box is None:
            continue
        score = 1.0
        if ok:
            lp = [lpv for (t, lpv), s in zip(toks, starts) if s + len(t) > prev_end and s < m.end()]
            score = float(np.exp(np.mean(lp))) if lp else 1.0
        dets.append({"box": box, "label": norm_label(o.get("label", "")), "raw_label": o.get("label"),
                     "score": round(score, 4)})
        prev_end = m.end()
    return dets


# ---------------------------------------------------------------- detect
async def detect(args):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=f"http://localhost:{args.port}/v1", api_key="EMPTY", timeout=600)
    model = (await client.models.list()).data[0].id
    out = RES / args.run; out.mkdir(parents=True, exist_ok=True)
    load = lambda n: encode_frame(load_image_bgr("val", n, args.upscale), 1920)  # 832*2 = 1664 px, no resize

    async def one(img):
        t0 = time.perf_counter()
        r = await client.chat.completions.create(
            model=model, messages=image_msg(img, PROMPT), temperature=0.0, max_tokens=2048,
            logprobs=True, extra_body=NO_THINK)
        lat = time.perf_counter() - t0
        c = r.choices[0]
        raw = c.message.content or ""
        toks = [(t.token, t.logprob) for t in c.logprobs.content] if c.logprobs and c.logprobs.content else None
        dets = parse_with_scores(raw, toks)
        return dets, raw, lat, lat, r.usage.completion_tokens, r.usage.prompt_tokens

    async def one_jev(img):
        """JEV-style: box-only generation (answer prefilled with "[["), then one 1-token 3-way question per box
        (vehicle / pedestrian / none) in parallel; label = argmax(vehicle, pedestrian), score = its share."""
        t0 = time.perf_counter()
        msgs = image_msg(img, PROMPT_JEV_BOXES) + [{"role": "assistant", "content": "[["}]
        r = await client.chat.completions.create(
            model=model, messages=msgs, temperature=0.0, max_tokens=2048,
            extra_body={**NO_THINK, "continue_final_message": True, "add_generation_prompt": False})
        raw = "[[" + (r.choices[0].message.content or "")
        t_gen = time.perf_counter() - t0
        boxes = []
        for b in parse_json_array(raw):
            if isinstance(b, dict):
                b = b.get("bbox_2d", b.get("bbox", []))
            cb = clean_box(b) if isinstance(b, list) else None
            if cb and cb not in boxes:
                boxes.append(cb)

        async def verify(box):
            q = PROMPT_JEV_VERIFY.format(x1=box[0], y1=box[1], x2=box[2], y2=box[3])
            v = await client.chat.completions.create(
                model=model, messages=image_msg(img, q), temperature=0.0, max_tokens=1,
                logprobs=True, top_logprobs=20, extra_body=NO_THINK)
            p = {"vehicle": 0.0, "pedestrian": 0.0, "none": 0.0}
            for t in v.choices[0].logprobs.content[0].top_logprobs:
                tok = t.token.strip().lower()
                k = "vehicle" if tok.startswith("veh") else "pedestrian" if tok.startswith("ped") else \
                    "none" if tok.startswith(("no", "neither")) else None
                if k and tok:
                    p[k] += math.exp(t.logprob)
            tot = sum(p.values())
            lab = "vehicle" if p["vehicle"] >= p["pedestrian"] else "pedestrian"
            return lab, (p[lab] / tot if tot > 0 else 0.0), {k: round(x, 4) for k, x in p.items()}

        res = await asyncio.gather(*(verify(b) for b in boxes))
        dets = [{"box": b, "label": lab, "score": round(s, 4), "p": p} for b, (lab, s, p) in zip(boxes, res)]
        return dets, raw, time.perf_counter() - t0, t_gen, r.usage.completion_tokens, r.usage.prompt_tokens

    fn = one_jev if args.method == "jev" else one
    await fn(load(SUBSET[0]))  # warm-up, not timed
    spec0 = spec_counters(args.port)
    f = open(out / "predictions.jsonl", "w")
    for i, name in enumerate(SUBSET):
        dets, raw, lat, t_gen, ntok, nprompt = await fn(load(name))
        f.write(json.dumps({"image": name, "latency": round(lat, 3), "gen_latency": round(t_gen, 3),
                            "completion_tokens": ntok, "prompt_tokens": nprompt, "method": args.method,
                            "detections": dets, "raw": raw}) + "\n"); f.flush()
        gts = load_gt("val", name)
        print(f"[{args.run}] {i + 1:3d}/{len(SUBSET)} {name} pred={len(dets)} gt={len(gts)} lat={lat:5.2f}s "
              f"tok={ntok}", flush=True)
    spec1 = spec_counters(args.port)
    d = {k: spec1.get(k, 0) - spec0.get(k, 0) for k in spec1}
    if d.get("drafts"):
        sp = {"draft_tokens": d["draft_tokens"], "accepted_tokens": d["accepted"], "drafts": d["drafts"],
              "acceptance_rate": round(d["accepted"] / max(d["draft_tokens"], 1), 4),
              "mean_acceptance_length": round(1 + d["accepted"] / d["drafts"], 3)}
        (out / "spec_decode.json").write_text(json.dumps(sp, indent=1)); print("spec decode:", sp)


def spec_counters(port):
    """Speculative-decoding counters from the vLLM Prometheus endpoint (empty dict on a non-MTP server)."""
    import urllib.request
    try:
        txt = urllib.request.urlopen(f"http://localhost:{port}/metrics", timeout=10).read().decode()
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, val = line.split("{")[0].split(" ")[0], line.rsplit(" ", 1)[1]
        for key, pat in [("accepted", "vllm:spec_decode_num_accepted_tokens_total"),
                         ("draft_tokens", "vllm:spec_decode_num_draft_tokens_total"),
                         ("drafts", "vllm:spec_decode_num_drafts_total")]:
            if name == pat:
                out[key] = out.get(key, 0) + float(val)
    return out


# ---------------------------------------------------------------- metrics
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(preds, gts, thr):
    """Greedy, descending score (COCO/VOC style). -> list of (pred_idx, gt_idx or -1, iou)."""
    used, res = set(), []
    for i in sorted(range(len(preds)), key=lambda i: -preds[i]["score"]):
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j not in used:
                v = iou(preds[i]["box"], g["box"])
                if v > best:
                    best, bj = v, j
        if best >= thr:
            used.add(bj); res.append((i, bj, best))
        else:
            res.append((i, -1, best))
    return res


def ap(scored, n_gt):
    """VOC all-point AP. scored = [(score, tp)]."""
    if not scored or not n_gt:
        return 0.0
    r = sorted(scored, key=lambda x: -x[0])
    tp = np.cumsum([x[1] for x in r]); fp = np.cumsum([1 - x[1] for x in r])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def metrics_for(recs):
    gts_all = {r["image"]: load_gt("val", r["image"]) for r in recs}
    m = {"images": len(recs)}
    # ---- classification: class-agnostic box matching, then compare labels on matched pairs
    for thr in (0.5, 0.3):
        conf = {g: {p: 0 for p in CLASSES + ["other"]} for g in CLASSES}
        for r in recs:
            gts, ps = gts_all[r["image"]], r["detections"]
            for i, j, _ in match(ps, gts, thr):
                if j >= 0:
                    conf[gts[j]["label"]][ps[i]["label"]] += 1
        n = sum(sum(v.values()) for v in conf.values())
        corr = sum(conf[c][c] for c in CLASSES)
        m[f"cls_acc@IoU{thr}"] = round(corr / n, 4) if n else 0.0
        m[f"cls_matched@IoU{thr}"] = n
        for c in CLASSES:
            row = sum(conf[c].values()); col = sum(conf[g][c] for g in CLASSES)
            m[f"cls_recall_{c}@IoU{thr}"] = round(conf[c][c] / row, 4) if row else 0.0
            m[f"cls_precision_{c}@IoU{thr}"] = round(conf[c][c] / col, 4) if col else 0.0
        m[f"confusion@IoU{thr}"] = conf
    # ---- per-class detection (class-aware matching)
    for c in CLASSES:
        n_gt = sum(sum(g["label"] == c for g in gts_all[r["image"]]) for r in recs)
        n_pred = sum(sum(d["label"] == c for d in r["detections"]) for r in recs)
        m[f"{c}_gt"], m[f"{c}_pred"] = n_gt, n_pred
        aps = {}
        for thr in [round(t, 2) for t in np.arange(0.3, 0.96, 0.05)]:
            scored, ious = [], []
            for r in recs:
                gts = [g for g in gts_all[r["image"]] if g["label"] == c]
                ps = [d for d in r["detections"] if d["label"] == c]
                for i, j, v in match(ps, gts, thr):
                    scored.append((ps[i]["score"], int(j >= 0)))
                    if j >= 0:
                        ious.append(v)
            aps[thr] = ap(scored, n_gt)
            if thr in (0.3, 0.5):
                tp = sum(s[1] for s in scored)
                P = tp / len(scored) if scored else 0.0; R = tp / n_gt if n_gt else 0.0
                m[f"{c}_P@IoU{thr}"], m[f"{c}_R@IoU{thr}"] = round(P, 4), round(R, 4)
                m[f"{c}_F1@IoU{thr}"] = round(2 * P * R / (P + R), 4) if P + R else 0.0
                m[f"{c}_AP@IoU{thr}"] = round(aps[thr], 4)
                m[f"{c}_meanIoU_TP@IoU{thr}"] = round(float(np.mean(ious)), 4) if ious else 0.0
        m[f"{c}_AP75"] = round(aps[0.75], 4)
        m[f"{c}_AP50:95"] = round(float(np.mean([aps[t] for t in aps if t >= 0.5 - 1e-9])), 4)
    for k in ["F1@IoU0.5", "AP@IoU0.5", "AP50:95", "F1@IoU0.3", "AP@IoU0.3"]:
        m[f"m{k}"] = round(float(np.mean([m[f"{c}_{k}"] for c in CLASSES])), 4)
    lats = np.array([r["latency"] for r in recs])
    m.update({"latency_mean_s": round(float(lats.mean()), 3), "latency_p90_s": round(float(np.percentile(lats, 90)), 3),
              "output_tokens_mean": round(float(np.mean([r["completion_tokens"] for r in recs])), 1),
              "other_label_preds": sum(d["label"] == "other" for r in recs for d in r["detections"]),
              "imgs_with_parse_fail": sum(1 for r in recs if r["raw"].strip() not in ("[]", "") and not r["detections"])})
    return m


def evaluate(args):
    order = ["base_up2x", "base_mtp_up2x", "base_jev_up2x", "lora_up2x", "lora_mtp_up2x", "lora_jev_up2x",
             "lorajev_up2x", "lorajev_mtp_up2x", "lorajev_jev_up2x"]
    runs = [r for r in order if (RES / r / "predictions.jsonl").exists()]
    runs += sorted(p.parent.name for p in RES.glob("*/predictions.jsonl") if p.parent.name not in runs)
    rows = []
    for run in runs:
        recs = [json.loads(l) for l in open(RES / run / "predictions.jsonl")]
        m = {"run": run} | metrics_for(recs)
        sp = RES / run / "spec_decode.json"
        if sp.exists():
            m |= {"mtp_" + k: v for k, v in json.loads(sp.read_text()).items() if k in ("acceptance_rate", "mean_acceptance_length")}
        (RES / run / "metrics.json").write_text(json.dumps(m, indent=2))
        rows.append(m)
        if "jev" in run:  # JEV keeps every box with a score; also report the score >= 0.5 operating point
            fr = [r | {"detections": [d for d in r["detections"] if d["score"] >= 0.5]} for r in recs]
            m2 = {"run": run + " (score>=0.5)"} | metrics_for(fr) | {k: m[k] for k in m if k.startswith("mtp_")}
            for k in ("latency_mean_s", "latency_p90_s", "output_tokens_mean"):
                m2[k] = m[k]
            (RES / run / "metrics_score0.5.json").write_text(json.dumps(m2, indent=2))
            rows.append(m2)

    def table(title, cols, note=""):
        md = f"### {title}\n\n{note}| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        return md + "\n".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows) + "\n\n"
    md = "# Constellation val subset (200 images, 2x upscaled): Qwen3.8-27B before / after LoRA\n\n"
    md += table("1. Classification (boxes matched class-agnostically, then labels compared)",
                ["run", "cls_matched@IoU0.5", "cls_acc@IoU0.5", "cls_recall_vehicle@IoU0.5",
                 "cls_recall_pedestrian@IoU0.5", "cls_matched@IoU0.3", "cls_acc@IoU0.3", "other_label_preds"])
    for r in rows:
        for thr in (0.5, 0.3):
            c = r[f"confusion@IoU{thr}"]
            md += (f"Confusion `{r['run']}` @IoU{thr} (rows = GT, cols = predicted): "
                   + "; ".join(f"GT {g}: " + ", ".join(f"{p} {n}" for p, n in c[g].items()) for g in CLASSES) + "\n\n")
    md += table("2. Box metrics, mean over the 2 classes",
                ["run", "mF1@IoU0.5", "mAP@IoU0.5", "mAP50:95", "mF1@IoU0.3", "mAP@IoU0.3"])
    for c in CLASSES:
        md += table(f"3{'ab'[CLASSES.index(c)]}. {c}",
                    ["run", f"{c}_gt", f"{c}_pred", f"{c}_P@IoU0.5", f"{c}_R@IoU0.5", f"{c}_F1@IoU0.5",
                     f"{c}_AP@IoU0.5", f"{c}_AP75", f"{c}_AP50:95", f"{c}_meanIoU_TP@IoU0.5",
                     f"{c}_P@IoU0.3", f"{c}_R@IoU0.3", f"{c}_F1@IoU0.3", f"{c}_AP@IoU0.3"])
    md += table("4. Latency (4x A100 TP=4, 1 image in flight; *_mtp / *_jev on the MTP server)",
                ["run", "latency_mean_s", "latency_p90_s", "output_tokens_mean", "mtp_acceptance_rate",
                 "mtp_mean_acceptance_length", "imgs_with_parse_fail"])
    (RES / "comparison.md").write_text(md)
    print(md)


# ---------------------------------------------------------------- vis
COL = {"vehicle": (0, 150, 255), "pedestrian": (0, 210, 0), "other": (255, 0, 255)}  # BGR: orange, green, magenta
MISS = (0, 0, 255)  # red: GT not found by any same-class prediction at IoU >= 0.3


def vis(args):
    out = HERE / "vis" / args.run; out.mkdir(parents=True, exist_ok=True)
    for r in map(json.loads, open(RES / args.run / "predictions.jsonl")):
        im = load_image_bgr("val", r["image"]); H, W = im.shape[:2]
        sx = lambda b: (int(b[0] / 1000 * W), int(b[1] / 1000 * H), int(b[2] / 1000 * W), int(b[3] / 1000 * H))
        gts = load_gt("val", r["image"]); n_miss = 0
        for c in CLASSES:
            gc = [g for g in gts if g["label"] == c]
            hit = {j for _, j, _ in match([d for d in r["detections"] if d["label"] == c], gc, 0.3) if j >= 0}
            for j, g in enumerate(gc):
                x1, y1, x2, y2 = sx(g["box"])
                if j in hit:
                    cv2.rectangle(im, (x1, y1), (x2, y2), (255, 255, 0), 1)
                else:
                    n_miss += 1; cv2.rectangle(im, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), MISS, 3)
        for d in r["detections"]:
            x1, y1, x2, y2 = sx(d["box"]); c = COL[d["label"]]
            cv2.rectangle(im, (x1, y1), (x2, y2), c, 2)
            cv2.putText(im, f"{d['label'][0].upper()} {d['score']:.2f}", (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
        cv2.rectangle(im, (0, 0), (W, 46), (0, 0, 0), -1)
        cv2.putText(im, f"{args.run} | {r['image']} | pred {len(r['detections'])} GT {len(load_gt('val', r['image']))}"
                    f" | missed {n_miss} | {r['latency']:.2f}s", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(im, "green=pedestrian  orange=vehicle  thin cyan=GT found  thick red=GT missed (IoU<0.3)", (8, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / r["image"]), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"-> {out}")


def main():
    ap_ = argparse.ArgumentParser()
    sp = ap_.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("detect"); p.add_argument("--run", required=True); p.add_argument("--port", type=int, default=8000)
    p.add_argument("--method", choices=["plain", "jev"], default="plain",
                   help="plain = JSON+label output (used on both the plain and the MTP server); jev = boxes + 1-token verify")
    p.add_argument("--upscale", type=float, default=UPSCALE)
    sp.add_parser("evaluate")
    p = sp.add_parser("vis"); p.add_argument("--run", required=True)
    a = ap_.parse_args()
    if a.cmd == "detect":
        asyncio.run(detect(a))
    else:
        {"evaluate": evaluate, "vis": vis}[a.cmd](a)


if __name__ == "__main__":
    main()
